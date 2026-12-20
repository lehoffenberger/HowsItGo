"""Stage 2: raw analysis -> four arrangements (master, hard, medium, easy).

Every level starts from the same raw notes and differs in:
  * how short a note may be before it is folded into a neighbour (reduce_line keeps the rhythm and
    the contour of the tune: the more important pitch survives, at its own place in the bar),
  * how finely the rhythm is quantized (and whether tuplets are allowed),
  * how the accompaniment is written (transcribed voicings -> fewer voices -> generated triads),
  * how much of the drum kit is kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil

import numpy as np

from . import LEVELS, harmony, lyrics, polyphonic, rhythm
from .rhythm import BeatGrid, Window, grid_spec

PART_NAMES = {"melody": "Melody", "chords": "Piano (chords)", "bass": "Bass", "drums": "Drums"}


@dataclass
class Ev:
    """A note/chord/drum hit in beats (unquantized)."""
    s: float
    e: float
    pitches: tuple[int, ...] = ()
    drums: tuple[str, ...] = ()
    vel: float = 0.8
    imp: float = 0.0


@dataclass
class QEvent:
    start: Fraction
    end: Fraction
    pitches: tuple[int, ...] = ()
    drums: tuple[str, ...] = ()
    vel: float = 0.8
    lyric: tuple[str, str] | None = None   # (syllable, MusicXML syllabic: single|begin|middle|end)

    def to_json(self) -> dict:
        d = {"t": round(float(self.start), 6), "d": round(float(self.end - self.start), 6), "v": round(self.vel, 2)}
        if self.lyric:
            d["l"] = self.lyric[0]
        if self.drums:
            d["k"] = list(self.drums)
        else:
            d["p"] = list(self.pitches)
        return d


@dataclass
class Staff:
    id: str
    clef: str  # treble | bass | percussion
    events: list[QEvent]


@dataclass
class Part:
    id: str
    name: str
    staves: list[Staff]
    windows: list[Window] = field(default_factory=list)

    def onsets(self) -> list[Fraction]:
        return sorted({e.start for st in self.staves for e in st.events})


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def metric_weight(b: float, bpb: int, compound: bool = False) -> float:
    pos = b % bpb
    frac = pos - np.floor(pos)
    if abs(pos) < 0.08 or abs(pos - bpb) < 0.08:
        return 1.0
    if bpb == 4 and abs(pos - 2) < 0.08:
        return 0.8
    if frac < 0.08 or frac > 0.92:
        return 0.6
    if compound and (abs(frac - 1 / 3) < 0.06 or abs(frac - 2 / 3) < 0.06):
        return 0.35
    if not compound and abs(frac - 0.5) < 0.08:
        return 0.35
    return 0.2


class ChordTrack:
    def __init__(self, chords: list[dict], n_beats: int):
        self.at = [None] * (n_beats + 8)
        self.segs = chords
        for c in chords:
            for b in range(max(0, c["start"]), min(len(self.at), c["end"])):
                self.at[b] = (c["root"], c["quality"])

    def get(self, b: float):
        i = int(np.floor(b))
        return self.at[i] if 0 <= i < len(self.at) else None

    def is_chord_tone(self, midi: int, b: float) -> bool:
        c = self.get(b)
        if not c:
            return False
        root, q = c
        return (midi - root) % 12 in harmony.QUALITIES[q][0]


def own_chromatics(line: list[Ev], scale: set[int], share: float = 0.04, focus: float = 0.6,
                   min_count: int = 4) -> set[int]:
    """Out-of-key pitch classes a line uses on purpose (a blues 3rd, a recurring raised 4th): one that
    fills at least `share` of the line's sounding time and is at least `focus` of all its out-of-key
    time. Slips scatter over many pitch classes; a song's own chromatic note keeps coming back."""
    total = sum(e.e - e.s for e in line)
    off: dict[int, float] = {}
    count: dict[int, int] = {}
    for e in line:
        pc = e.pitches[0] % 12
        if pc not in scale:
            off[pc] = off.get(pc, 0.0) + e.e - e.s
            count[pc] = count.get(pc, 0) + 1
    all_off = sum(off.values())
    return {pc for pc, t in off.items() if t >= share * total and t >= focus * all_off and count[pc] >= min_count}


def lock_to_key(raw: dict[str, list[Ev]], scale: set[int], ct: ChordTrack) -> dict[str, list[Ev]]:
    """Keep the notes in the key. Tune and bass notes that stray (other than a line's own recurring
    chromatic note, see own_chromatics) are moved to the scale tone they most likely meant (see
    harmony.lock_pitch); stray accompaniment notes are dropped, since in a chord they are nearly
    always a neighbouring string's overtone or a smeared attack, not a wrong-but-real note."""
    out = dict(raw)
    kept = set(scale)
    for pid in ("melody", "bass"):
        line = raw.get(pid) or []
        own = scale | own_chromatics(line, scale)
        kept |= own
        fixed = []
        for i, ev in enumerate(line):
            p = ev.pitches[0]
            if p % 12 not in own:
                near = [n.pitches[0] for n in line[max(0, i - 2):i + 3] if n is not ev]
                ctx = float(np.mean(near)) if near else None
                p = harmony.lock_pitch(p, scale, ctx, lambda m, b=ev.s: ct.is_chord_tone(m, b))
                ev = Ev(ev.s, ev.e, (p,), ev.drums, ev.vel, ev.imp)
            fixed.append(ev)
        out[pid] = fixed
    out["chords"] = [ev for ev in raw.get("chords") or [] if ev.pitches[0] % 12 in kept]
    return out


def importance(ev: Ev, bpb: int, ct: ChordTrack, compound: bool = False) -> float:
    dur = min(ev.e - ev.s, 2.0) / 2.0
    tone = 0.2 if ev.pitches and ct.is_chord_tone(ev.pitches[0], ev.s) else 0.0
    return 0.4 * metric_weight(ev.s, bpb, compound) + 0.35 * dur + 0.15 * ev.vel + tone


def quantize(events: list[Ev], spec: rhythm.GridSpec, n_beats: int, bpb: int, grid: BeatGrid,
             cluster_s: float = 0.035) -> tuple[list[tuple[QEvent, Ev]], list[Window], Fraction]:
    """Returns the quantized events, the windows, and how finely this part's timing resolves (beats)."""
    if not events:
        return [], [Window(b, 1, 1, spec.compound) for b in range(n_beats)], spec.end_res
    starts = np.array([e.s for e in events])
    clusters = rhythm.cluster_onsets(starts, grid.spb, cluster_s)
    onsets = np.array([c[0] for c in clusters])
    resolved = rhythm.resolvable(onsets, n_beats, spec, grid.spb)
    windows = rhythm.choose_windows(onsets, n_beats, spec, bpb, grid.spb, resolved)
    Q = rhythm.Quantizer(windows, spec, resolved[2])
    out = []
    end_cap = Fraction(n_beats)
    for ct, idxs in clusters:
        qs = Q.onset(ct)
        if qs >= end_cap or qs < 0:
            continue
        for i in idxs:
            ev = events[i]
            qe = min(Q.end(ev.e, qs), end_cap)
            out.append((QEvent(qs, qe, ev.pitches, ev.drums, ev.vel), ev))
    return out, windows, resolved[2]


def _snap_end(q: Fraction, windows_by_beat: dict[int, Window]) -> Fraction:
    """Make sure an end time inside a tuplet window lies on that window's grid."""
    b = int(np.floor(float(q)))
    w = windows_by_beat.get(b)
    if w is None or not w.cross or q == w.start:
        return q
    rel = q - w.start
    if rel % w.step:
        return w.start + (rel // w.step + 1) * w.step
    return q


def voice_line(qev: list[QEvent], mono: bool, gap_fill: Fraction, windows: list[Window],
               drum: bool = False) -> list[QEvent]:
    """Merge events sharing a start, then make the line non-overlapping and tidy small gaps.

    drum=True: every hit lasts until the next hit or the end of its beat/tuplet window.
    """
    by_start: dict[Fraction, list[QEvent]] = {}
    for q in qev:
        by_start.setdefault(q.start, []).append(q)
    merged: list[QEvent] = []
    for s in sorted(by_start):
        grp = by_start[s]
        if mono and grp[0].pitches:
            best = max(grp, key=lambda q: q.vel)
            merged.append(QEvent(s, best.end, best.pitches, (), best.vel))
        else:
            pitches = tuple(sorted({p for q in grp for p in q.pitches}))
            drums = tuple(sorted({d for q in grp for d in q.drums}))
            merged.append(QEvent(s, max(q.end for q in grp), pitches, drums, max(q.vel for q in grp)))
    wb = {k: w for w in windows for k in range(w.start, w.end)}
    for i, q in enumerate(merged):
        nxt = merged[i + 1].start if i + 1 < len(merged) else None
        if drum:
            b = int(np.floor(float(q.start)))
            cap = Fraction(wb[b].end if b in wb else b + 1)
            q.end = min(cap, nxt) if nxt is not None else cap
            continue
        if nxt is not None:
            if q.end > nxt:
                q.end = nxt
            elif nxt - q.end < gap_fill:
                q.end = nxt
        q.end = _snap_end(q.end, wb)
        if nxt is not None and q.end > nxt:
            q.end = nxt
    return [q for q in merged if q.end > q.start]


def reduce_line(notes: list[Ev], min_len: float, bpb: int, ct: ChordTrack, max_gap: float = 0.25,
                compound: bool = False) -> list[Ev]:
    """Simplify a line without losing its tune.

    Notes shorter than `min_len` beats are merged with an adjacent neighbour (the shorter one, so runs
    pair up: four 16ths become two 8ths on the 8th-note positions). Of the two pitches the more important
    one survives (metric position, length, loudness, chord tone), and it keeps its own start: a grace
    note before a downbeat is given to the note before it rather than pulling the downbeat early.
    """
    ns = [Ev(n.s, n.e, n.pitches, (), n.vel) for n in sorted(notes, key=lambda e: e.s)]
    imp = lambda n: importance(n, bpb, ct, compound)  # noqa: E731
    while True:
        short = sorted((i for i, n in enumerate(ns) if n.e - n.s < min_len - 1e-6), key=lambda i: ns[i].e - ns[i].s)
        for i in short:
            n = ns[i]
            left = i - 1 if i > 0 and n.s - ns[i - 1].e < max_gap else None
            right = i + 1 if i + 1 < len(ns) and ns[i + 1].s - n.e < max_gap else None
            if left is None and right is None:
                continue
            if left is None or right is None:
                j = right if left is None else left
            else:
                j = left if ns[left].e - ns[left].s <= ns[right].e - ns[right].s else right
            a, b = (j, i) if j < i else (i, j)
            A, B = ns[a], ns[b]
            if imp(A) >= imp(B):                      # earlier note absorbs the later one
                ns[a:b + 1] = [Ev(A.s, B.e, A.pitches, (), max(A.vel, B.vel))]
            else:                                    # later note wins: earlier one's time goes back
                if a > 0 and A.s - ns[a - 1].e < max_gap:
                    ns[a - 1] = Ev(ns[a - 1].s, A.e, ns[a - 1].pitches, (), ns[a - 1].vel)
                del ns[a]
            break
        else:
            break
    # isolated short notes: strong ones stay (quantizing gives them a readable length), the rest go
    return [n for n in ns if n.e - n.s >= min_len - 1e-6 or imp(n) >= 0.45]


def fold_outliers(evs: list[QEvent], span: int) -> None:
    """Move only the notes that stick out of a `span`-semitone window around the median by octaves."""
    ps = [p for e in evs for p in e.pitches]
    if not ps:
        return
    med = float(np.median(ps))
    for e in evs:
        e.pitches = tuple(p + 12 if p < med - span / 2 else p - 12 if p > med + span / 2 else p for p in e.pitches)


def voicing(root: int, quality: str, prev: tuple[int, ...] | None, sevenths: bool) -> tuple[int, ...]:
    q = harmony.SEVENTHS[quality] if sevenths else harmony.SIMPLE[quality]
    pcs = [(root + i) % 12 for i in harmony.QUALITIES[q][0]]
    best, best_cost = None, 1e9
    for inv in range(len(pcs)):
        order = pcs[inv:] + pcs[:inv]
        for low in range(53, 68):
            if low % 12 != order[0]:
                continue
            notes = [low]
            for pc in order[1:]:
                n = notes[-1] + 1
                while n % 12 != pc:
                    n += 1
                notes.append(n)
            if notes[-1] > 79:
                continue
            if prev:
                cost = sum(abs(a - b) for a, b in zip(sorted(notes), sorted(prev))) + 0.1 * abs(np.mean(notes) - 66)
            else:
                cost = abs(np.mean(notes) - 66)
            if cost < best_cost:
                best, best_cost = tuple(notes), cost
    return best or tuple(60 + p for p in pcs)


def bass_root(root: int) -> int:
    n = 36 + root
    return n + 12 if n < 40 else n


# --------------------------------------------------------------------------------------
# level builders per part
# --------------------------------------------------------------------------------------

# shortest note kept as its own note (quarter notes); shorter ones are folded into a neighbour
MIN_LEN = {"master": 0.12, "hard": 0.25, "medium": 0.5, "easy": 0.5}


def _min_len(level: str, grid: BeatGrid) -> float:
    """MIN_LEN in beats (a compound beat is a dotted quarter)."""
    return MIN_LEN[level] / float(grid.unit)


def _gap(level: str, part: str = "melody", grid: BeatGrid | None = None) -> Fraction:
    """Gaps shorter than this (beats) are absorbed into the previous note (fewer tiny rests)."""
    if grid is not None and grid.compound:   # 8ths are thirds of a beat
        if part != "melody" and level == "master":
            return Fraction(1, 3)
        return {"master": Fraction(1, 6), "hard": Fraction(1, 3), "medium": Fraction(1, 3), "easy": Fraction(2, 3)}[level]
    if part != "melody" and level == "master":
        return Fraction(1, 2)
    return {"master": Fraction(1, 4), "hard": Fraction(1, 2), "medium": Fraction(1, 2), "easy": Fraction(1)}[level]


def _fill(level: str, part: str, grid: BeatGrid, res: Fraction) -> Fraction:
    """_gap, widened for a loosely timed line: when its timing only resolves 8ths, a gap under a beat is
    a breath between legato notes, not a rest worth writing."""
    gap = _gap(level, part, grid)
    return max(gap, 2 * res) if res > grid_spec(level, grid.compound).end_res else gap


def build_melody(raw: list[Ev], level: str, ctx) -> Part | None:
    if not raw:
        return None
    n_beats, bpb, grid, ct = ctx["n_beats"], ctx["bpb"], ctx["grid"], ctx["ct"]
    notes = reduce_line(raw, _min_len(level, grid), bpb, ct, compound=grid.compound)
    q, windows, res = quantize(notes, grid_spec(level, grid.compound), n_beats, bpb, grid)
    evs = voice_line([a for a, _ in q], True, _fill(level, "melody", grid, res), windows)
    if level == "easy":
        fold_outliers(evs, 19)
    clef = "treble" if not evs or np.median([p for e in evs for p in e.pitches]) >= 57 else "bass"
    return Part("melody", PART_NAMES["melody"], [Staff("main", clef, evs)], windows)


def build_bass(raw: list[Ev], level: str, ctx) -> Part | None:
    if not raw:
        return None
    n_beats, bpb, grid, ct = ctx["n_beats"], ctx["bpb"], ctx["grid"], ctx["ct"]
    notes = reduce_line(raw, _min_len(level, grid), bpb, ct, compound=grid.compound)
    q, windows, res = quantize(notes, grid_spec(level, grid.compound), n_beats, bpb, grid)
    evs = voice_line([a for a, _ in q], True, _fill(level, "bass", grid, res), windows)
    if level == "easy":  # keep it in a comfortable bass-clef range
        for e in evs:
            e.pitches = tuple(p + 12 if p < 36 else p - 12 if p > 57 else p for p in e.pitches)
    return Part("bass", PART_NAMES["bass"], [Staff("main", "bass", evs)], windows)


def _melody_over(mel: list[QEvent], a: Fraction, b: Fraction, min_overlap: Fraction = Fraction(1, 4)) -> list[int]:
    """Melody pitches sounding for at least min_overlap beats (or all of a shorter span) within [a, b)."""
    need = min(min_overlap, b - a)
    return [e.pitches[0] for e in mel if e.pitches and min(b, e.end) - max(a, e.start) >= need]


def _clashes(p: int, melody: list[int], cover: bool = True) -> bool:
    """A chord tone grates against the tune a half step (or a minor 9th) away from a tune note, F against
    E. With cover, a tone at or above the tune also counts: it would cover a tune sung in the treble.
    (A low, bass-clef tune is accompanied from above, as a guitar or a pianist's right hand would.)"""
    return any(abs(m - p) % 12 == 1 or (cover and p >= m - 1) for m in melody)


def fit_under_melody(pitches: tuple[int, ...], chord_pcs: list[int], melody: list[int], low: int = 36,
                     cover: bool = True) -> tuple[int, ...]:
    """Chord tones re-chosen so none clashes with the melody: a clashing tone moves down an octave if
    that clears it, else becomes the nearest other chord tone that doesn't clash, else is dropped."""
    if not melody:
        return pitches
    out = []
    for p in pitches:
        if not _clashes(p, melody, cover):
            out.append(p)
            continue
        q = p - 12
        while q >= low and _clashes(q, melody, cover) and cover and any(q >= m - 1 for m in melody):
            q -= 12
        if q >= low and not _clashes(q, melody, cover):
            out.append(q)
            continue
        alts = sorted((n for pc in chord_pcs for n in range(low + (pc - low) % 12, p + 13, 12)
                       if not _clashes(n, melody, cover)), key=lambda n: (abs(n - p), n))
        if alts:
            out.append(alts[0])
    return tuple(sorted(set(out)))


def _treble_tune(mel: list[QEvent]) -> bool:
    ps = [e.pitches[0] for e in mel if e.pitches]
    return bool(ps) and float(np.median(ps)) >= 60


def _generated_accompaniment(level: str, ctx) -> Part | None:
    """Triads (sevenths above Easy) voiced close to each other, root in the left hand; struck on every
    bar (Easy) or half bar (the other levels) that the chord lasts."""
    ct: ChordTrack = ctx["ct"]
    bpb, n_beats = ctx["bpb"], ctx["n_beats"]
    segs = [c for c in ct.segs if c["start"] < n_beats]
    if not segs:
        return None
    rh, lh = [], []
    prev = None
    mel = ctx.get("melody") or []
    cover = _treble_tune(mel)
    every = bpb if level == "easy" or bpb % 2 else bpb // 2
    for c in segs:
        s, e = max(0, c["start"]), min(n_beats, c["end"])
        if e <= s:
            continue
        v = voicing(c["root"], c["quality"], prev, level != "easy")
        prev = v
        root = bass_root(c["root"])
        strikes = sorted({s} | {b for b in range(s, e) if b % every == 0})
        pcs = [(c["root"] + k) % 12 for k in harmony.QUALITIES[harmony.SIMPLE[c["quality"]]][0]]
        for a, b in zip(strikes, strikes[1:] + [e]):
            over = _melody_over(mel, Fraction(a), Fraction(b))
            vv = fit_under_melody(v, pcs, over, low=48, cover=cover) or v[:1]
            rh.append(QEvent(Fraction(a), Fraction(b), vv, (), 0.6))
            lh.append(QEvent(Fraction(a), Fraction(b), fit_under_melody((root,), pcs[:1], over, cover=cover) or (root,), (), 0.7))
    return Part("chords", PART_NAMES["chords"], [Staff("rh", "treble", rh), Staff("lh", "bass", lh)],
                [Window(b, 1, 1, ctx["grid"].compound) for b in range(n_beats)])


ACCOMP_STYLES = ("auto", "played", "block", "arpeggio")


def accomp_style(analysis: dict, level: str) -> str:
    """How the piano part is written at this level: "played" (the transcribed notes), "block" (generated
    block chords) or "arpeggio" (generated broken chords). The reader's choice, or automatically: block
    chords on Easy, arpeggios on Medium and Hard for songs that stay in their key (pop, folk, a strummed
    guitar, where a transcription of the strum is mostly noise), and the notes as played on Master.
    Easy always uses generated chords unless arpeggios are asked for."""
    style = analysis.get("accomp") or "auto"
    if style == "auto":
        if level == "easy":
            return "block"
        if level in ("medium", "hard") and harmony.key_locked(analysis):
            return "arpeggio"
        return "played"
    if style == "played" and level == "easy":
        return "block"
    return style


# broken-chord figures, as chord tones counted up from the root (0 root, 1 third, 2 fifth, 3 octave,
# 4 tenth); restarted at each chord change
ARPEGGIO = {"compound": (0, 1, 2, 3, 2, 1), "simple": (0, 2, 3, 2)}


def _arpeggio_accompaniment(level: str, ctx) -> Part | None:
    """Broken chords in the left hand in 8th notes (quarters on Easy in simple meters), the way a
    pianist covers a strummed guitar: root, 3rd, 5th, octave and back in 6/8, root-5th-octave-5th in 4/4."""
    ct: ChordTrack = ctx["ct"]
    grid: BeatGrid = ctx["grid"]
    n_beats = ctx["n_beats"]
    segs = [c for c in ct.segs if c["start"] < n_beats]
    if not segs:
        return None
    compound = grid.compound
    mel = ctx.get("melody") or []
    cover = _treble_tune(mel)
    step = Fraction(1, 3) if compound else Fraction(1, 1) if level == "easy" else Fraction(1, 2)
    figure = ARPEGGIO["compound" if compound else "simple"]
    lh = []
    for c in segs:
        s, e = max(0, c["start"]), min(n_beats, c["end"])
        if e <= s:
            continue
        q = harmony.SIMPLE[c["quality"]]
        iv = harmony.QUALITIES[q][0]
        root = bass_root(c["root"])
        tones = [root + iv[0], root + iv[1], root + iv[2], root + 12, root + 12 + iv[1]]
        pcs = [(c["root"] + k) % 12 for k in iv]
        t, i = Fraction(s), 0
        while t < e:
            u = min(t + step, Fraction(e))
            p = tones[figure[i % len(figure)]]
            fit = fit_under_melody((p,), pcs, _melody_over(mel, t, u, Fraction(1, 6)), cover=cover)
            if fit:
                lh.append(QEvent(t, u, fit[:1], (), 0.62 if i % len(figure) else 0.72))
            t = u
            i += 1
    return Part("chords", PART_NAMES["chords"], [Staff("lh", "bass", lh)],
                [Window(b, 1, 3 if compound else 1 if level == "easy" else 2, compound) for b in range(n_beats)])


def build_chords(raw: list[Ev], level: str, ctx) -> Part | None:
    style = ctx.get("accomp", "played")
    if style == "arpeggio":
        return _arpeggio_accompaniment(level, ctx)
    if style == "block" or level == "easy" or not raw:
        return _generated_accompaniment(level, ctx)
    n_beats, bpb, grid = ctx["n_beats"], ctx["bpb"], ctx["grid"]
    notes = raw
    if level != "master":
        notes = [n for n in raw if (n.e - n.s) >= 0.15 or n.vel >= 0.5]
    q, windows, res = quantize(notes, grid_spec(level, grid.compound), n_beats, bpb, grid, cluster_s=0.06)
    max_rh, max_lh = (5, 4) if level == "master" else (3, 2)
    staves = []
    for sid, clef, sel, cap in (("rh", "treble", lambda p: p >= 60, max_rh), ("lh", "bass", lambda p: p < 60, max_lh)):
        hand = [QEvent(a.start, a.end, tuple(p for p in a.pitches if sel(p)), (), a.vel) for a, _ in q]
        hand = [h for h in hand if h.pitches]
        line = voice_line(hand, False, _gap(level, "chords", grid), windows)
        for ev in line:
            if len(ev.pitches) > cap:  # keep outer voices + strongest inner ones
                ps = sorted(ev.pitches)
                ev.pitches = tuple(sorted(set([ps[0], ps[-1]] + ps[1:-1][-(cap - 2):]))) if cap >= 2 else (ps[-1],)
        staves.append(Staff(sid, clef, line))
    return Part("chords", PART_NAMES["chords"], staves, windows)


def build_drums(raw: list[tuple[float, str, float]], level: str, ctx) -> Part | None:
    style = ctx.get("drums", "played")
    if style == "off":
        return None
    if style == "groove":
        return _groove(raw, level, ctx)
    if not raw:
        return None
    n_beats, bpb, grid = ctx["n_beats"], ctx["bpb"], ctx["grid"]
    hits = [(b, d, v) for b, d, v in raw]
    if level != "master":             # no ghost notes
        hits = [(b, d, v) for b, d, v in hits if not (d == "snare" and v < 0.3)]
    if level == "easy":                # crashes only on downbeats, otherwise they're hats
        hits = [(b, "crash" if d == "crash" and abs(b % bpb) < 0.2 else ("hat" if d == "crash" else d), v)
                for b, d, v in hits]
    evs = [Ev(b, b + 0.25, (), (d,), v) for b, d, v in hits]
    q, windows, res = quantize(evs, grid_spec(level, grid.compound), n_beats, bpb, grid)
    line = voice_line([a for a, _ in q], False, Fraction(0), windows, drum=True)
    return Part("drums", PART_NAMES["drums"], [Staff("main", "percussion", line)], windows)


DRUM_STYLES = ("auto", "played", "groove", "off")


def drum_style(analysis: dict, level: str) -> str:
    """How the drum part is written at this level: "played" (the transcribed hits), "groove" (one clean
    pattern per 8-bar section, from the hits, or a plain beat for the meter when the song has no drums)
    or "off". Automatically: the hits on Master, the groove on the other levels, none for a drumless song."""
    style = analysis.get("drums_style") or "auto"
    if style != "auto":
        return style
    if not analysis["parts"].get("drums"):
        return "off"
    return "played" if level == "master" else "groove"


def _plain_beat(bpb: int, compound: bool, steps: int) -> dict[str, set[int]]:
    """A beat for the meter, in 8th-note steps: kick on 1 (and the middle of a 4-beat bar), snare on
    the backbeats, hi-hat on every 8th."""
    n = bpb * steps
    if bpb == 3 and not compound:            # waltz: kick on 1, snare on 2 and 3
        kick, snare = {0}, {steps, 2 * steps}
    elif bpb % 2 == 0:
        kick = {b * steps for b in range(0, bpb, 2)}
        snare = {b * steps for b in range(1, bpb, 2)}
    else:                                    # 5/4, 7/8...: kick on 1, snare on the last beat
        kick, snare = {0}, {(bpb - 1) * steps}
    return {"kick": kick, "snare": snare, "hat": set(range(n))}


def _groove(raw: list[tuple[float, str, float]], level: str, ctx) -> Part | None:
    """A drummer's part rather than a transcript: in each 8-bar section, the hits that come back in at
    least half of its bars (fills and stray detections drop out), repeated on every bar where the
    recording has drums. With no drums in the recording: a plain beat wherever there are chords."""
    grid: BeatGrid = ctx["grid"]
    bpb, n_beats, ct = ctx["bpb"], ctx["n_beats"], ctx["ct"]
    compound = grid.compound
    steps = 3 if compound else 2           # 8th notes
    n_bars, per_bar = n_beats // bpb, bpb * steps
    kit = ("kick", "snare", "hat")
    bars: dict[int, dict[str, set[int]]] = {}
    for b, d, v in raw:
        d = "hat" if d == "crash" else d
        if d not in kit or (d == "snare" and v < 0.3):   # ghost notes (and quiet misreadings) don't vote
            continue
        k = int(round(b * steps))
        bar, pos = divmod(k, per_bar)
        if 0 <= bar < n_bars and abs(b * steps - k) < 0.35:
            bars.setdefault(bar, {x: set() for x in kit})[d].add(pos)
    active = {bar for bar, hits in bars.items() if sum(len(h) for h in hits.values()) >= 3}

    def majority(group):
        return {d: {pos for pos in range(per_bar) if sum(pos in bars[g][d] for g in group) * 2 >= len(group)}
                for d in kit}

    if active:
        whole = majority(sorted(active))
        pattern = {}
        for s in range(0, n_bars, 8):
            group = [g for g in range(s, s + 8) if g in active]
            pat = majority(group) if len(group) >= 2 else whole
            if not pat["kick"] and not pat["snare"]:
                pat = whole
            for g in group:
                pattern[g] = pat
    else:
        beat = _plain_beat(bpb, compound, steps)
        played = {int(c["start"] // bpb) for c in ct.segs} | {int(c["end"] - 1) // bpb for c in ct.segs}
        for c in ct.segs:
            played |= set(range(int(c["start"] // bpb), int((c["end"] - 1) // bpb) + 1))
        pattern = {g: beat for g in played if 0 <= g < n_bars}
    if not pattern:
        return None
    vel = {"kick": 0.8, "snare": 0.75, "hat": 0.5}
    evs = []
    prev = None
    for g in sorted(pattern):
        pat = pattern[g]
        for pos in range(per_bar):
            on_beat = pos % steps == 0
            ds = tuple(d for d in kit if pos in pat[d] and (level != "easy" or on_beat))
            if ds:
                t = Fraction(g * per_bar + pos, steps)
                evs.append(QEvent(t, t + Fraction(1, steps), (), ds, max(vel[d] for d in ds)))
        if prev is None or g - prev > 1:   # a crash where the drums come in
            evs.append(QEvent(Fraction(g * bpb), Fraction(g * bpb) + Fraction(1, steps), (), ("crash",), 0.8))
        prev = g
    windows = [Window(b, 1, 1 if level == "easy" else steps, compound) for b in range(n_beats)]
    line = voice_line(evs, False, Fraction(0), windows, drum=True)
    return Part("drums", PART_NAMES["drums"], [Staff("main", "percussion", line)], windows)


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------

TRANSPOSE_RANGE = 6   # semitones either way: every key is within a tritone


def transposed(analysis: dict) -> dict:
    """The analysis as it is written: every pitch, chord and the key moved by the reader's transposition
    (analysis["transpose"], semitones). The stored analysis keeps the recording's own pitches."""
    n = int(analysis.get("transpose") or 0)
    if not n:
        return analysis
    a = dict(analysis)
    a["parts"] = {pid: notes if pid == "drums" else [[x[0], x[1], x[2] + n, *x[3:]] for x in notes]
                  for pid, notes in analysis["parts"].items()}
    a["chords"] = [{**c, "root": (c["root"] + n) % 12} for c in analysis["chords"]]
    a["key"] = {**analysis["key"], "tonic": (analysis["key"]["tonic"] + n) % 12}
    return a


def build_level(analysis: dict, level: str) -> dict:
    grid = BeatGrid.from_dict(analysis["grid"])
    bpb = grid.beats_per_bar
    swing = bool(analysis.get("swing")) and level != "master" and not grid.compound
    end_beat = float(grid.to_beats([analysis["duration"]])[0])
    n_bars = max(1, ceil(end_beat / bpb))
    n_beats = n_bars * bpb
    ct = ChordTrack(analysis["chords"], n_beats)
    ctx = {"grid": grid, "bpb": bpb, "n_beats": n_beats, "ct": ct, "accomp": accomp_style(analysis, level),
           "drums": drum_style(analysis, level)}

    def beats(ts):
        b = grid.to_beats(ts) if len(ts) else np.zeros(0)
        return rhythm.swing_warp(b) if swing else b

    P = analysis["parts"]
    raw: dict[str, list] = {}
    lyr = analysis.get("lyrics") or {}
    for pid in ("melody", "chords", "bass"):
        notes = P.get(pid, [])
        if pid == "melody" and lyr.get("heard"):
            notes = lyrics.split_at_words(notes, lyr["heard"])
        if pid == "chords":
            notes = polyphonic.drop_high_blips(notes)
        if notes:
            on = beats([n[0] for n in notes])
            off = beats([n[1] for n in notes])
            raw[pid] = sorted([Ev(float(a), float(max(b, a + 0.05)), (int(n[2]),), (), float(n[3]))
                               for a, b, n in zip(on, off, notes)], key=lambda e: e.s)
        else:
            raw[pid] = []
    scale = harmony.lock_scale(analysis)
    if scale:
        raw = lock_to_key(raw, scale, ct)
    dr = P.get("drums", [])
    raw["drums"] = [(float(b), h[1], float(h[2])) for b, h in zip(beats([h[0] for h in dr]), dr)] if dr else []

    melody = build_melody(raw["melody"], level, ctx)
    ctx["melody"] = melody.staves[0].events if melody else []
    if melody and lyr.get("words"):
        ws = lyr["words"]
        lyrics.attach(melody.staves[0].events, list(zip(beats([w[0] for w in ws]), beats([w[1] for w in ws]),
                                                         [w[2] for w in ws])), lyr.get("language") or "en")
    parts = [p for p in (melody, build_chords(raw["chords"], level, ctx),
                         build_bass(raw["bass"], level, ctx), build_drums(raw["drums"], level, ctx))
             if p is not None and any(st.events for st in p.staves)]

    # chord symbols for this level
    flats = harmony.uses_flats(analysis["key"]["tonic"], analysis["key"]["mode"])
    symbols = []
    for c in analysis["chords"]:
        if c["start"] >= n_beats:
            continue
        q = c["quality"] if level == "master" else harmony.SIMPLE[c["quality"]] if level == "easy" else harmony.SEVENTHS[c["quality"]]
        s = c["start"]
        name = harmony.chord_name(c["root"], q, flats)
        if symbols and (symbols[-1]["name"] == name or symbols[-1]["start"] == s):
            if symbols[-1]["start"] == s and symbols[-1]["name"] != name:
                symbols[-1].update(name=name, root=c["root"], quality=q)
            symbols[-1]["end"] = min(c["end"], n_beats)
            continue
        symbols.append({"start": s, "end": min(c["end"], n_beats), "name": name, "root": c["root"], "quality": q})

    poly = rhythm.detect_polyrhythms({p.id: (p.windows, p.onsets()) for p in parts}, bpb,
                                     {p.id: p.name for p in parts}, grid.compound)
    return {"level": level, "beats_per_bar": bpb, "n_bars": n_bars, "n_beats": n_beats,
            "compound": grid.compound, "time_sig": grid.time_sig, "beat_unit": float(grid.unit),
            "swing": swing, "parts": parts, "chords": symbols, "polyrhythms": poly}


def level_to_json(lv: dict) -> dict:
    return {
        "level": lv["level"], "beats_per_bar": lv["beats_per_bar"], "n_bars": lv["n_bars"],
        "n_beats": lv["n_beats"], "time_sig": lv["time_sig"], "beat_unit": lv["beat_unit"], "swing": lv["swing"], "chords": lv["chords"], "polyrhythms": lv["polyrhythms"],
        "parts": [{"id": p.id, "name": p.name,
                   "staves": [{"id": s.id, "clef": s.clef} for s in p.staves],
                   "events": sorted([e.to_json() for s in p.staves for e in s.events], key=lambda d: d["t"])}
                  for p in lv["parts"]],
    }


def build_all(analysis: dict) -> dict[str, dict]:
    return {lv: build_level(analysis, lv) for lv in LEVELS}
