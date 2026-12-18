"""Stage 2: raw analysis -> five arrangements (master, hard, medium, easy, beginner).

Every level starts from the same raw notes and differs in:
  * which notes survive (importance = metric position + duration + loudness + chord-tone),
  * how finely the rhythm is quantized (and whether tuplets are allowed),
  * how the accompaniment is written (transcribed voicings -> generated triads -> single roots),
  * how much of the drum kit is kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil

import numpy as np

from . import LEVELS, harmony, rhythm
from .rhythm import GRIDS, BeatGrid, Window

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

    def to_json(self) -> dict:
        d = {"t": round(float(self.start), 6), "d": round(float(self.end - self.start), 6), "v": round(self.vel, 2)}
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

def metric_weight(b: float, bpb: int) -> float:
    pos = b % bpb
    frac = pos - np.floor(pos)
    if abs(pos) < 0.08 or abs(pos - bpb) < 0.08:
        return 1.0
    if bpb == 4 and abs(pos - 2) < 0.08:
        return 0.8
    if frac < 0.08 or frac > 0.92:
        return 0.6
    if abs(frac - 0.5) < 0.08:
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


def importance(ev: Ev, bpb: int, ct: ChordTrack) -> float:
    dur = min(ev.e - ev.s, 2.0) / 2.0
    tone = 0.2 if ev.pitches and ct.is_chord_tone(ev.pitches[0], ev.s) else 0.0
    return 0.4 * metric_weight(ev.s, bpb) + 0.35 * dur + 0.15 * ev.vel + tone


def quantize(events: list[Ev], spec: rhythm.GridSpec, n_beats: int, bpb: int, grid: BeatGrid,
             cluster_s: float = 0.035) -> tuple[list[tuple[QEvent, Ev]], list[Window]]:
    if not events:
        return [], [Window(b, 1, 1) for b in range(n_beats)]
    starts = np.array([e.s for e in events])
    clusters = rhythm.cluster_onsets(starts, grid.spb, cluster_s)
    windows = rhythm.choose_windows(np.array([c[0] for c in clusters]), n_beats, spec, bpb, grid.spb)
    Q = rhythm.Quantizer(windows, spec)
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
    return out, windows


def _snap_end(q: Fraction, windows_by_beat: dict[int, Window]) -> Fraction:
    """Make sure an end time inside a tuplet window lies on that window's grid."""
    b = int(np.floor(float(q)))
    w = windows_by_beat.get(b)
    if w is None or not w.tuplet or q == w.start:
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


def skeleton(notes: list[Ev], slot: int, n_beats: int, ct: ChordTrack, merge_same: bool = False) -> list[QEvent]:
    """One note per slot: the note that best represents that stretch of time."""
    out: list[QEvent] = []
    srcs: list[Ev] = []
    for b0 in range(0, n_beats, slot):
        b1 = b0 + slot
        cands = [n for n in notes if n.s < b1 - 0.12 and n.e > b0 + 0.12]
        if not cands:
            continue

        def score(n: Ev) -> float:
            ov = (min(n.e, b1) - max(n.s, b0)) / slot
            return ov + 0.5 * (abs(n.s - b0) < 0.3) + 0.3 * ct.is_chord_tone(n.pitches[0], b0) + 0.2 * n.vel + 0.2 * n.imp

        best = max(cands, key=score)
        if out and out[-1].end == b0 and (srcs[-1] is best or (merge_same and out[-1].pitches == best.pitches)):
            out[-1].end = Fraction(b1)
            continue
        out.append(QEvent(Fraction(b0), Fraction(b1), best.pitches, (), best.vel))
        srcs.append(best)
    return out


def clamp_range(evs: list[QEvent], span: int) -> None:
    """Fold notes by octaves into a range of `span` semitones around the line's median."""
    ps = [p for e in evs for p in e.pitches]
    if not ps:
        return
    lo = int(np.median(ps)) - span // 2
    hi = lo + span
    for e in evs:
        new = []
        for p in e.pitches:
            while p < lo:
                p += 12
            while p > hi:
                p -= 12
            new.append(p)
        e.pitches = tuple(new)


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

def _gap(level: str, part: str = "melody") -> Fraction:
    """Gaps shorter than this are absorbed into the previous note (fewer tiny rests)."""
    if part != "melody" and level in ("master", "hard"):
        return Fraction(1, 2)
    return {"master": Fraction(1, 4), "hard": Fraction(1, 4), "medium": Fraction(1, 2),
            "easy": Fraction(1), "beginner": Fraction(2)}[level]


def build_melody(raw: list[Ev], level: str, ctx) -> Part | None:
    if not raw:
        return None
    n_beats, bpb, grid, ct = ctx["n_beats"], ctx["bpb"], ctx["grid"], ctx["ct"]
    for ev in raw:
        ev.imp = importance(ev, bpb, ct)
    spec = GRIDS[level]
    if level in ("easy", "beginner"):
        slot = 1 if level == "easy" else (2 if bpb % 2 == 0 else bpb)
        evs = skeleton(raw, slot, n_beats, ct, merge_same=(level == "beginner"))
        clamp_range(evs, 12 if level == "easy" else 9)
        windows = [Window(b, 1, 1) for b in range(n_beats)]
    else:
        notes = raw
        if level == "hard":
            notes = [n for i, n in enumerate(raw) if not (n.e - n.s < 0.12 and i + 1 < len(raw)
                                                           and raw[i + 1].s - n.e < 0.15)]
        elif level == "medium":
            notes = [n for n in raw if (n.e - n.s) >= 0.3 or n.imp >= 0.55]
        q, windows = quantize(notes, spec, n_beats, bpb, grid)
        evs = voice_line([a for a, _ in q], True, _gap(level), windows)
    clef = "treble" if not evs or np.median([p for e in evs for p in e.pitches]) >= 57 else "bass"
    return Part("melody", PART_NAMES["melody"], [Staff("main", clef, evs)], windows)


def build_bass(raw: list[Ev], level: str, ctx) -> Part | None:
    if not raw:
        return None
    n_beats, bpb, grid, ct = ctx["n_beats"], ctx["bpb"], ctx["grid"], ctx["ct"]
    for ev in raw:
        ev.imp = importance(ev, bpb, ct)
    spec = GRIDS[level]
    if level in ("easy", "beginner"):
        slot = 1 if level == "easy" else (2 if bpb % 2 == 0 else bpb)
        evs = skeleton(raw, slot, n_beats, ct, merge_same=True)
        for e in evs:  # keep it in a comfortable bass-clef range
            e.pitches = tuple(p + 12 * ((40 - p + 11) // 12) if p < 40 else p - 12 * ((p - 55 + 11) // 12) if p > 55 else p
                              for p in e.pitches)
        windows = [Window(b, 1, 1) for b in range(n_beats)]
    else:
        notes = raw
        if level == "hard":
            notes = [n for n in raw if n.e - n.s >= 0.12]
        elif level == "medium":
            notes = [n for n in raw if (n.e - n.s) >= 0.3 or n.imp >= 0.6]
        q, windows = quantize(notes, spec, n_beats, bpb, grid)
        evs = voice_line([a for a, _ in q], True, _gap(level, "bass"), windows)
    return Part("bass", PART_NAMES["bass"], [Staff("main", "bass", evs)], windows)


def _generated_accompaniment(level: str, ctx) -> Part | None:
    ct: ChordTrack = ctx["ct"]
    bpb, n_beats = ctx["bpb"], ctx["n_beats"]
    segs = [c for c in ct.segs if c["start"] < n_beats]
    if not segs:
        return None
    rh, lh = [], []
    prev = None
    sevenths = level in ("master", "hard")
    for c in segs:
        s, e = max(0, c["start"]), min(n_beats, c["end"])
        if e <= s:
            continue
        if level == "beginner":
            # one root per bar (two in 4/4 if the chord changes mid-bar)
            pass
        v = voicing(c["root"], c["quality"], prev, sevenths)
        prev = v
        root = bass_root(c["root"])
        if level in ("easy", "beginner"):
            strikes = [s]
        else:  # re-strike on each half bar the chord spans
            half = bpb // 2 if bpb % 2 == 0 else bpb
            strikes = sorted({s} | {b for b in range(s, e) if b % half == 0})
        for a, b in zip(strikes, strikes[1:] + [e]):
            if level != "beginner":
                rh.append(QEvent(Fraction(a), Fraction(b), v, (), 0.6))
            lh.append(QEvent(Fraction(a), Fraction(b), (root,), (), 0.7))
    if level == "beginner":
        # simplify to at most one root per bar (or per half bar in even meters)
        slot = 2 if bpb % 2 == 0 else bpb
        out = []
        for b0 in range(0, n_beats, slot):
            here = [q for q in lh if q.start <= b0 < q.end] or [q for q in lh if b0 <= q.start < b0 + slot]
            if not here:
                continue
            p = here[0].pitches
            if out and out[-1].pitches == p and out[-1].end == b0 and (b0 % bpb) != 0:
                out[-1].end = Fraction(b0 + slot)
            else:
                out.append(QEvent(Fraction(b0), Fraction(b0 + slot), p, (), 0.7))
        return Part("chords", "Piano (left hand)", [Staff("lh", "bass", out)],
                    [Window(b, 1, 1) for b in range(n_beats)])
    return Part("chords", PART_NAMES["chords"], [Staff("rh", "treble", rh), Staff("lh", "bass", lh)],
                [Window(b, 1, 1) for b in range(n_beats)])


def build_chords(raw: list[Ev], level: str, ctx) -> Part | None:
    if level in ("medium", "easy", "beginner") or not raw:
        return _generated_accompaniment(level, ctx)
    n_beats, bpb, grid = ctx["n_beats"], ctx["bpb"], ctx["grid"]
    notes = raw
    if level == "hard":
        notes = [n for n in raw if (n.e - n.s) >= 0.15 or n.vel >= 0.5]
    q, windows = quantize(notes, GRIDS[level], n_beats, bpb, grid, cluster_s=0.06)
    max_rh, max_lh = (6, 4) if level == "master" else (3, 2)
    staves = []
    for sid, clef, sel, cap in (("rh", "treble", lambda p: p >= 60, max_rh), ("lh", "bass", lambda p: p < 60, max_lh)):
        hand = [QEvent(a.start, a.end, tuple(p for p in a.pitches if sel(p)), (), a.vel) for a, _ in q]
        hand = [h for h in hand if h.pitches]
        line = voice_line(hand, False, _gap(level, "chords"), windows)
        for ev in line:
            if len(ev.pitches) > cap:  # keep outer voices + strongest inner ones
                ps = sorted(ev.pitches)
                ev.pitches = tuple(sorted(set([ps[0], ps[-1]] + ps[1:-1][-(cap - 2):]))) if cap >= 2 else (ps[-1],)
        staves.append(Staff(sid, clef, line))
    return Part("chords", PART_NAMES["chords"], staves, windows)


def build_drums(raw: list[tuple[float, str, float]], level: str, ctx) -> Part | None:
    if not raw:
        return None
    n_beats, bpb, grid = ctx["n_beats"], ctx["bpb"], ctx["grid"]
    hits = [(b, d, v) for b, d, v in raw]
    if level in ("hard", "medium", "easy", "beginner"):
        hits = [(b, d, v) for b, d, v in hits if not (d == "snare" and v < 0.3)]
    if level in ("medium", "easy", "beginner"):
        hits = [(b, "crash" if d == "crash" and abs(b % bpb) < 0.2 else ("hat" if d == "crash" else d), v)
                for b, d, v in hits]
    if level in ("easy", "beginner"):
        near = lambda b: abs(b - round(b)) < 0.18  # noqa: E731
        ks = [(float(round(b)), d, v) for b, d, v in hits if d in ("kick", "snare") and near(b)]
        if level == "easy":
            hat_beats = {round(b) for b, d, _ in hits if d == "hat"}
            if len(hat_beats) > 0.4 * n_beats:
                ks += [(float(b), "hat", 0.6) for b in range(n_beats)
                       if any(abs(b - hb) <= 1 for hb in hat_beats)]
            ks += [(float(round(b)), "crash", v) for b, d, v in hits if d == "crash" and near(b)]
        hits = ks
    evs = [Ev(b, b + 0.25, (), (d,), v) for b, d, v in hits]
    q, windows = quantize(evs, GRIDS[level], n_beats, bpb, grid)
    line = voice_line([a for a, _ in q], False, Fraction(0), windows, drum=True)
    return Part("drums", PART_NAMES["drums"], [Staff("main", "percussion", line)], windows)


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------

def build_level(analysis: dict, level: str) -> dict:
    grid = BeatGrid.from_dict(analysis["grid"])
    bpb = grid.beats_per_bar
    swing = bool(analysis.get("swing")) and level != "master"
    end_beat = float(grid.to_beats([analysis["duration"]])[0])
    n_bars = max(1, ceil(end_beat / bpb))
    n_beats = n_bars * bpb
    ct = ChordTrack(analysis["chords"], n_beats)
    ctx = {"grid": grid, "bpb": bpb, "n_beats": n_beats, "ct": ct}

    def beats(ts):
        b = grid.to_beats(ts) if len(ts) else np.zeros(0)
        return rhythm.swing_warp(b) if swing else b

    P = analysis["parts"]
    raw: dict[str, list] = {}
    for pid in ("melody", "chords", "bass"):
        notes = P.get(pid, [])
        if notes:
            on = beats([n[0] for n in notes])
            off = beats([n[1] for n in notes])
            raw[pid] = sorted([Ev(float(a), float(max(b, a + 0.05)), (int(n[2]),), (), float(n[3]))
                               for a, b, n in zip(on, off, notes)], key=lambda e: e.s)
        else:
            raw[pid] = []
    dr = P.get("drums", [])
    raw["drums"] = [(float(b), h[1], float(h[2])) for b, h in zip(beats([h[0] for h in dr]), dr)] if dr else []

    parts = [p for p in (build_melody(raw["melody"], level, ctx), build_chords(raw["chords"], level, ctx),
                         build_bass(raw["bass"], level, ctx), build_drums(raw["drums"], level, ctx))
             if p is not None and any(st.events for st in p.staves)]

    # chord symbols for this level
    flats = harmony.uses_flats(analysis["key"]["tonic"], analysis["key"]["mode"])
    symbols = []
    for c in analysis["chords"]:
        if c["start"] >= n_beats:
            continue
        q = c["quality"] if level == "master" else harmony.SEVENTHS[c["quality"]] if level == "hard" else harmony.SIMPLE[c["quality"]]
        s = c["start"]
        if level == "beginner":
            slot = 2 if bpb % 2 == 0 else bpb
            s = (s // slot) * slot
        name = harmony.chord_name(c["root"], q, flats)
        if symbols and (symbols[-1]["name"] == name or symbols[-1]["start"] == s):
            if symbols[-1]["start"] == s and symbols[-1]["name"] != name and level != "beginner":
                symbols[-1].update(name=name, root=c["root"], quality=q)
            symbols[-1]["end"] = min(c["end"], n_beats)
            continue
        symbols.append({"start": s, "end": min(c["end"], n_beats), "name": name, "root": c["root"], "quality": q})

    poly = rhythm.detect_polyrhythms({p.id: (p.windows, p.onsets()) for p in parts}, bpb,
                                     {p.id: p.name for p in parts})
    return {"level": level, "beats_per_bar": bpb, "n_bars": n_bars, "n_beats": n_beats,
            "swing": swing, "parts": parts, "chords": symbols, "polyrhythms": poly}


def level_to_json(lv: dict) -> dict:
    return {
        "level": lv["level"], "beats_per_bar": lv["beats_per_bar"], "n_bars": lv["n_bars"],
        "n_beats": lv["n_beats"], "swing": lv["swing"], "chords": lv["chords"], "polyrhythms": lv["polyrhythms"],
        "parts": [{"id": p.id, "name": p.name,
                   "staves": [{"id": s.id, "clef": s.clef} for s in p.staves],
                   "events": sorted([e.to_json() for s in p.staves for e in s.events], key=lambda d: d["t"])}
                  for p in lv["parts"]],
    }


def build_all(analysis: dict) -> dict[str, dict]:
    return {lv: build_level(analysis, lv) for lv in LEVELS}
