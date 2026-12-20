"""Beat grid, meter, quantization (with per-beat tuplet choice), swing and polyrhythm detection.

Score time is measured in *beats* (quarter notes). Beat 0 is the first downbeat.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable

import librosa
import numpy as np

# --------------------------------------------------------------------------------------
# Beat grid
# --------------------------------------------------------------------------------------


# time signatures we write: name -> (beats per bar, compound?). A compound beat is a dotted quarter
# split in three 8ths; a simple beat is a quarter split in two.
TIME_SIGS = {"2/4": (2, False), "3/4": (3, False), "4/4": (4, False),
             "6/8": (2, True), "9/8": (3, True), "12/8": (4, True)}


def time_sig_name(beats_per_bar: int, compound: bool) -> str:
    return f"{beats_per_bar * 3}/8" if compound else f"{beats_per_bar}/4"


@dataclass
class BeatGrid:
    times: np.ndarray  # time (s) of score beats 0..N; beat 0 is the first downbeat
    beats_per_bar: int
    bpm: float         # beats per minute (dotted quarters in compound meters)
    compound: bool = False

    @property
    def sub(self) -> int:
        """8th notes per beat."""
        return 3 if self.compound else 2

    @property
    def unit(self) -> Fraction:
        """Quarter notes per beat."""
        return Fraction(3, 2) if self.compound else Fraction(1)

    @property
    def time_sig(self) -> str:
        return time_sig_name(self.beats_per_bar, self.compound)

    def to_beats(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        idx = np.arange(len(self.times), dtype=float)
        b = np.interp(t, self.times, idx)
        lo, hi = t < self.times[0], t > self.times[-1]
        if lo.any():
            b[lo] = (t[lo] - self.times[0]) / (self.times[1] - self.times[0])
        if hi.any():
            b[hi] = idx[-1] + (t[hi] - self.times[-1]) / (self.times[-1] - self.times[-2])
        return b

    def to_time(self, b) -> np.ndarray:
        b = np.atleast_1d(np.asarray(b, dtype=float))
        idx = np.arange(len(self.times), dtype=float)
        t = np.interp(b, idx, self.times)
        lo, hi = b < 0, b > idx[-1]
        if lo.any():
            t[lo] = self.times[0] + b[lo] * (self.times[1] - self.times[0])
        if hi.any():
            t[hi] = self.times[-1] + (b[hi] - idx[-1]) * (self.times[-1] - self.times[-2])
        return t

    def spb(self, b: float) -> float:
        """Seconds per beat around score beat b."""
        i = int(np.clip(np.floor(b), 0, len(self.times) - 2))
        return float(self.times[i + 1] - self.times[i])

    def eighths(self) -> np.ndarray:
        """Times of every 8th note (beat 0 = 8th 0), one beat of margin past the end."""
        b = np.arange(0, len(self.times) * self.sub) / self.sub
        return self.to_time(b)

    def to_dict(self) -> dict:
        return {"times": [round(float(x), 4) for x in self.times],
                "beats_per_bar": self.beats_per_bar, "bpm": round(self.bpm, 2), "compound": self.compound,
                "time_sig": self.time_sig}

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        return cls(np.asarray(d["times"], float), int(d["beats_per_bar"]), float(d["bpm"]),
                   bool(d.get("compound", False)))


def _regularize(beats: np.ndarray) -> np.ndarray:
    """Fill missed beats and drop doubled ones so the grid is roughly even."""
    if len(beats) < 3:
        return beats
    med = float(np.median(np.diff(beats)))
    out = [float(beats[0])]
    for b in beats[1:]:
        gap = b - out[-1]
        if gap < 0.6 * med:
            continue
        n = int(round(gap / med))
        start = out[-1]
        out.extend(start + gap * k / n for k in range(1, n))  # fill missed beats evenly
        out.append(float(b))
    return np.asarray(out)


def _zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def _subdivide(beats: np.ndarray, d: int) -> np.ndarray:
    """d evenly spaced points per beat interval (the last beat gets its predecessor's spacing)."""
    if d == 1:
        return beats.copy()
    ext = np.r_[beats, beats[-1] + (beats[-1] - beats[-2])]
    return np.concatenate([ext[i] + (ext[i + 1] - ext[i]) * np.arange(d) / d for i in range(len(beats))])


def _sample(env: np.ndarray, frames: np.ndarray, w: int = 2) -> np.ndarray:
    return np.array([env[max(0, f - w):f + w + 1].max() if 0 <= f < len(env) else 0.0 for f in frames])


def _corr(a: np.ndarray, ind: np.ndarray) -> float:
    if a.std() < 1e-9 or ind.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, ind)[0, 1])


def estimate_grid(y_mix: np.ndarray, sr: int, first_onset: float, y_low: np.ndarray | None = None,
                  y_harm: np.ndarray | None = None, hop: int = 512, meter: str | int | None = None,
                  notes: dict[str, list[tuple[float, float]]] | None = None,
                  log: Callable[[str], None] = lambda s: None) -> BeatGrid:
    """Beat tracking, then the meter: simple (beats of two 8ths) or compound (beats of three 8ths,
    6/8 and 12/8), how many beats to a bar, and where the downbeats are.

    The 8th-note pulse is found first; the beat is the grouping of 8ths (two or three) whose
    accents - kick and snare hits, bass and long tune notes - line up best; the bar is the grouping
    of beats whose first beat has the most low-end attacks and harmonic changes.
    `notes` maps line name -> [(onset, duration)] of transcribed monophonic lines (tune, bass);
    `meter` forces a time signature ("6/8", or 3 / 4 for 3/4 / 4/4).
    """
    duration = len(y_mix) / sr
    oenv = librosa.onset.onset_strength(y=y_mix, sr=sr, hop_length=hop, aggregate=np.median)
    tempo, frames = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, trim=False)
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    if len(beats) < 6:
        step = 60.0 / tempo
        beats = np.arange(max(first_onset, 0.0), duration + step, step)
    beats = _regularize(beats)
    P = float(np.median(np.diff(beats)))

    forced = None
    if isinstance(meter, int) or (isinstance(meter, str) and meter.isdigit()):
        meter = f"{int(meter)}/4"
    if isinstance(meter, str) and meter in TIME_SIGS:
        forced = TIME_SIGS[meter]

    # ---- features
    low_src = y_low if y_low is not None else y_mix
    low_env = librosa.onset.onset_strength(y=low_src, sr=sr, hop_length=hop, fmax=220, n_mels=24)
    perc_env = librosa.onset.onset_strength(y=low_src, sr=sr, hop_length=hop) if y_low is not None else oenv
    chroma = librosa.feature.chroma_cqt(y=y_harm if y_harm is not None else y_mix, sr=sr, hop_length=hop)
    n_fr = chroma.shape[1]

    flat = [x for v in notes.values() for x in v] if isinstance(notes, dict) else list(notes or [])

    def note_weight(t: np.ndarray) -> np.ndarray:
        """Per grid point: summed (capped) length of the notes that start there."""
        w = np.zeros(len(t))
        if not flat or len(t) < 2:
            return w
        half = 0.5 * float(np.median(np.diff(t)))
        for on, dur in flat:
            k = int(np.searchsorted(t, on))
            cand = [j for j in (k - 1, k) if 0 <= j < len(t)]
            j = min(cand, key=lambda j: abs(t[j] - on))
            if abs(t[j] - on) < half:
                w[j] += min(dur, 4 * half)
        return w

    # ---- the 8th-note pulse: subdivide the tracked beat in 2 or 3, or take it as is when it is fast
    def inside(d: int) -> float:
        """Onset strength at the points splitting each tracked beat in d, relative to on the beats."""
        t = _subdivide(beats, d)
        k = np.arange(len(t))
        env = _sample(oenv, librosa.time_to_frames(t, sr=sr, hop_length=hop), 1)
        return float(env[k % d != 0].mean() / (env[k % d == 0].mean() + 1e-9))

    r2, r3 = inside(2), inside(3)
    # How do the tune and bass split a beat? Pairs of notes that fill one tracked beat are long-short
    # (2:1, compound) or even / dotted (1:1, 3:1, simple); three even notes per beat are compound,
    # four are simple. Uses only note-to-note spacing, so it doesn't depend on where the tracker put
    # the beats (rubato singing drifts against them). Log-likelihood ratio, compound vs simple.
    llr, n_in = 0.0, 0
    for line in (notes or {}).values() if isinstance(notes, dict) else ([notes] if notes else []):
        on = np.sort(np.array([o for o, _ in line]))
        io = np.diff(on)
        for i in range(len(io) - 1):
            a2, b2 = io[i], io[i + 1]
            if abs(a2 + b2 - P) < 0.15 * P:
                n_in += 1
                r = a2 / (a2 + b2)
                g = lambda m, sd=0.06: np.exp(-0.5 * ((r - m) / sd) ** 2)  # noqa: E731
                pc = 0.45 * g(1 / 3) + 0.45 * g(2 / 3) + 0.1 * g(0.5) + 0.02
                ps = 0.6 * g(0.5) + 0.2 * g(0.25) + 0.2 * g(0.75) + 0.02
                llr += float(np.log(pc / ps))
            if i + 2 < len(io):
                three = io[i:i + 3]
                if abs(three.sum() - P) < 0.12 * P and np.all(np.abs(three - P / 3) < 0.25 * P / 3):
                    llr += 1.5
            if i + 3 < len(io):
                four = io[i:i + 4]
                if abs(four.sum() - P) < 0.12 * P and np.all(np.abs(four - P / 4) < 0.25 * P / 4):
                    llr -= 1.5
    n_notes = sum(len(v) for v in notes.values()) if isinstance(notes, dict) else len(notes or [])
    few_inside = max(r2, r3) < 0.25 and n_in < 0.1 * max(1, n_notes)
    if P < 0.3 or (P < 0.42 and few_inside):
        d = 1      # the tracked beats are fast and nothing happens between them: they are the 8ths
    else:
        # onsets between the tracked beats vote too: 8ths at the halves (simple) or thirds (compound)
        vote = llr + 10.0 * float(np.log((r3 + 0.05) / (r2 + 0.05)))
        # each note pair is weak, noisy evidence (a sung dotted rhythm sits between 2:1 and 3:1), so the
        # tune must lean compound by ~0.3 per pair on average, not just add up over a long song
        margin = 4 + 0.3 * n_in
        d = 3 if vote > margin else 2 if vote < -margin else (3 if (r3 > 0.25 and r3 > 1.5 * r2) else 2)
    eighths = _subdivide(beats, d)
    ef = librosa.time_to_frames(eighths, sr=sr, hop_length=hop)
    # harmonic change at each 8th (chords change on beats, rarely in between)
    efc = np.clip(ef, 0, n_fr - 1)
    seg8 = np.stack([chroma[:, efc[i]:max(efc[i] + 1, efc[i + 1] if i + 1 < len(efc) else efc[i] + 2)].mean(1)
                     for i in range(len(efc))], axis=1)
    seg8 = seg8 / (np.linalg.norm(seg8, axis=0, keepdims=True) + 1e-9)
    change8 = np.r_[0.0, 1.0 - np.sum(seg8[:, 1:] * seg8[:, :-1], axis=0)]
    accent = (_zscore(_sample(low_env, ef)) + _zscore(_sample(perc_env, ef)) + 0.5 * _zscore(_sample(oenv, ef))
              + 0.5 * _zscore(change8))
    nw = note_weight(eighths)
    if nw.any():
        accent = accent + _zscore(nw)

    # ---- the beat: groups of 2 or 3 8ths, at the phase where accents line up
    k = np.arange(len(eighths))

    def grouping(g: int) -> tuple[float, int]:
        cs = [_corr(accent, (k % g == p).astype(float)) for p in range(g)]
        return max(cs), int(np.argmax(cs))

    (c2, p2), (c3, p3) = grouping(2), grouping(3)
    if forced is not None:
        compound = forced[1]
    else:
        compound = c3 > 1.2 * c2 + 0.04
    g, p = (3, p3) if compound else (2, p2)
    bt = eighths[p::g]
    if len(bt) < 4:
        bt, compound = beats, False

    # ---- the bar: groupings of beats; downbeats get low-end attacks and harmonic changes
    bf = librosa.time_to_frames(bt, sr=sr, hop_length=hop)
    low_at = _sample(low_env, bf)
    seg = np.stack([chroma[:, min(bf[i], n_fr - 1):max(min(bf[i], n_fr - 1) + 1, min(bf[i + 1] if i + 1 < len(bf) else bf[i] + 4, n_fr))].mean(1)
                    for i in range(len(bf))], axis=1)
    seg = seg / (np.linalg.norm(seg, axis=0, keepdims=True) + 1e-9)
    change = np.r_[0.0, 1.0 - np.sum(seg[:, 1:] * seg[:, :-1], axis=0)]
    dsc = _zscore(low_at) + _zscore(change)
    bw = note_weight(bt)
    if bw.any():
        dsc = dsc + 0.5 * _zscore(bw)

    def best(m: int) -> tuple[float, int]:
        scores = [dsc[q::m].mean() if len(dsc[q::m]) else -9 for q in range(m)]
        q = int(np.argmax(scores))
        return float(scores[q] - dsc.mean()), q

    s4, q4 = best(4)
    s3, q3 = best(3)
    s2, q2 = best(2)
    bpm = 60.0 / float(np.median(np.diff(bt)))
    if forced is not None:
        bpb = forced[0]
    elif compound:
        # 6/8 or 12/8: 12/8 for slow pulses whose harmony moves in 4-beat bars
        bpb = 4 if (bpm < 60 and s4 >= 0.8 * s2) else 2
    else:
        # duple music also alternates strong/weak every 2 beats; triple music cannot
        bpb = 3 if (s3 > 1.4 * max(s4, s2) and s3 > 0.5) else 4
    phase = {4: q4, 3: q3, 2: q2}[bpb]
    log(f"inside beats: onsets /2 {r2:.2f} /3 {r3:.2f}, notes llr(3:2) {llr:+.1f} n={n_in}; 8th pulse = tracked beat/{d}; beat grouping 2:{c2:.2f} 3:{c3:.2f} -> {'compound' if compound else 'simple'}; "
        f"tempo ~{bpm:.1f} bpm, meter {time_sig_name(bpb, compound)} (bar scores 4:{s4:.2f} 3:{s3:.2f} 2:{s2:.2f})")

    # ---- extend the grid before the first and after the last beat
    step0 = float(np.median(np.diff(bt[:9])))
    step1 = float(np.median(np.diff(bt[-9:])))
    pre = []
    t = bt[0] - step0
    while t > min(0.0, first_onset) - 2 * bpb * step0:
        pre.insert(0, t)
        t -= step0
    post = []
    t = bt[-1] + step1
    while t < duration + 2 * bpb * step1:
        post.append(t)
        t += step1
    times = np.r_[pre, bt, post]
    n_pre = len(pre)
    downbeats = [k for k in range(len(times)) if (k - n_pre - phase) % bpb == 0]
    tol = 0.15 * step0
    origin = max([k for k in downbeats if times[k] <= first_onset + tol] or [downbeats[0]])
    times = times[origin:]
    return BeatGrid(times=times, beats_per_bar=bpb, bpm=bpm, compound=compound)


def regrid(grid: BeatGrid, time_sig: str | None = None, shift: int = 0, duration: float | None = None) -> BeatGrid:
    """Re-read the same 8th-note pulse in another time signature and/or move bar 1 by `shift` 8ths
    (positive = later). Used for the reader's corrections; no audio needed."""
    bpb, compound = TIME_SIGS.get(time_sig, (grid.beats_per_bar, grid.compound))
    e = grid.eighths()
    step = float(np.median(np.diff(e)))
    lead = int(np.ceil(3 * bpb * 3))      # room to move the origin backwards
    e = np.r_[e[0] - step * np.arange(lead, 0, -1), e]
    origin = lead + shift
    if origin < 0:
        origin = 0
    g = 3 if compound else 2
    times = e[origin::g]
    if duration is not None:   # trim / extend to cover the clip plus a bar
        while times[-1] < duration + bpb * (times[-1] - times[-2]):
            times = np.r_[times, 2 * times[-1] - times[-2]]
    bpm = 60.0 / float(np.median(np.diff(times)))
    return BeatGrid(times=times, beats_per_bar=bpb, bpm=bpm, compound=compound)


def calibrate_phase(grid: BeatGrid, onset_times: np.ndarray, log: Callable[[str], None] = lambda s: None) -> BeatGrid:
    """Beat trackers place beats at onset-envelope peaks, which lag the true attacks by a few tens
    of ms. Shift the grid so percussive/bass attacks sit on the 8th-note grid on average."""
    if len(onset_times) < 8:
        return grid
    total = 0.0
    for _ in range(3):
        b = grid.to_beats(onset_times)
        dev = b - np.round(b * grid.sub) / grid.sub
        dev = dev[np.abs(dev) < 0.4 / grid.sub]
        if len(dev) < 8:
            break
        shift = float(np.median(dev)) * float(np.median(np.diff(grid.times)))
        if abs(shift) < 0.002:
            break
        grid = BeatGrid(grid.times + shift, grid.beats_per_bar, grid.bpm, grid.compound)
        total += shift
    log(f"grid phase calibrated by {total * 1000:+.0f} ms")
    return grid


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------

SIGMA = 0.035          # s: typical human timing jitter
COLLIDE = 6.0          # cost for two distinct onsets snapping to the same grid point
PENALTY = {1: 0.0, 2: 0.3, 4: 0.9, 8: 3.5, 3: 1.6, 6: 4.5}
# compound beats: 8ths (3) and 16ths (6) are plain, duplets (2, written as dotted 8ths) are the exception
PENALTY_COMPOUND = {1: 0.0, 3: 0.3, 6: 0.9, 12: 3.5, 2: 1.6, 4: 4.5}
Q3_PENALTY = 2.4       # quarter-note triplets across two beats


@dataclass(frozen=True)
class Window:
    start: int   # first beat
    length: int  # beats (1, or 2 for quarter-note triplets)
    div: int     # grid points per window
    compound: bool = False

    @property
    def step(self) -> Fraction:
        return Fraction(self.length, self.div)

    @property
    def cross(self) -> bool:
        """A grid foreign to the meter: triplets in simple time, duplets in compound time."""
        return self.div in (2, 4, 8) if self.compound else self.div % 3 == 0

    @property
    def tuplet(self) -> bool:
        """Written with a tuplet bracket (compound duplets are written as dotted notes instead)."""
        return self.cross and not self.compound

    @property
    def end(self) -> int:
        return self.start + self.length

    def to_dict(self) -> dict:
        return {"s": self.start, "l": self.length, "d": self.div}


@dataclass
class GridSpec:
    divs: tuple[int, ...]      # allowed subdivisions of a single beat
    q3: bool                   # allow quarter-note triplets over 2 beats
    end_res: Fraction          # resolution for note ends in empty / plain windows
    compound: bool = False
    penalty: dict = None

    def __post_init__(self):
        if self.penalty is None:
            self.penalty = PENALTY_COMPOUND if self.compound else PENALTY


GRIDS = {
    "master": GridSpec((1, 2, 4, 3, 6), True, Fraction(1, 4)),   # 16ths, triplets, sextuplets
    "hard": GridSpec((1, 2, 4, 3), False, Fraction(1, 4)),       # 16ths and 8th-note triplets
    "medium": GridSpec((1, 2), False, Fraction(1, 2)),           # 8ths
    "easy": GridSpec((1, 2), False, Fraction(1, 2)),             # 8ths
}
GRIDS_COMPOUND = {
    "master": GridSpec((1, 3, 6, 2, 4), False, Fraction(1, 6), True),  # 8ths, 16ths, duplets
    "hard": GridSpec((1, 3, 6, 2), False, Fraction(1, 6), True),
    "medium": GridSpec((1, 3), False, Fraction(1, 3), True),          # 8ths
    "easy": GridSpec((1, 3), False, Fraction(1, 3), True),            # 8ths
}


def grid_spec(level: str, compound: bool = False) -> GridSpec:
    return (GRIDS_COMPOUND if compound else GRIDS)[level]


SIGMAS = (0.025, 0.035, 0.05, 0.07, 0.1, 0.13)   # candidate jitter (s): tight playing ... loose singing
RESOLVE = 2.0          # a subdivision is offered only if its step is at least this many jitter widths


def estimate_jitter(onsets_beats: np.ndarray, spb: float, spec: "GridSpec") -> float:
    """Timing jitter (s) of one part: the width that best explains where onsets fall inside the beat.

    Onsets are modelled as a mixture of Gaussians at the grid points, weighted by the same prior the
    quantizer uses (on the beat > 8ths > 16ths > triplets). Tight playing piles up at the points;
    loose singing spreads around the beat. Too few onsets to tell: the default.
    """
    x = np.mod(np.asarray(onsets_beats, float), 1.0)
    if len(x) < 16:
        return SIGMA
    pts: dict[Fraction, float] = {}
    for d in sorted(spec.penalty, key=spec.penalty.get):
        for k in range(d):
            pts.setdefault(Fraction(k, d), float(np.exp(-spec.penalty[d] / 2)))
    means = np.array([float(k) for k in pts])
    w = np.array(list(pts.values()))
    w /= w.sum()
    dist = (x[:, None] - means[None, :] + 0.5) % 1.0 - 0.5
    best, best_ll = SIGMA, -np.inf
    for s in SIGMAS:
        sb = s / spb
        lik = np.exp(-0.5 * (dist / sb) ** 2) / (np.sqrt(2 * np.pi) * sb)
        ll = float(np.log((lik * w).sum(1) + 1e-300).sum())
        if ll > best_ll:
            best, best_ll = s, ll
    return best


def _cost(pos: np.ndarray, spb: float, length: int, div: int, sigma: float = SIGMA) -> float:
    step = length / div
    k = np.clip(np.round(pos / step), 0, div)
    dev = (pos - k * step) * spb
    c = float(np.minimum((dev / sigma) ** 2, 9.0).sum())
    _, counts = np.unique(k, return_counts=True)
    return c + COLLIDE * float((counts - 1).sum())


def resolvable(onsets: np.ndarray, n_beats: int, spec: GridSpec,
               spb: Callable[[float], float]) -> tuple[tuple[int, ...], float, Fraction]:
    """The subdivisions this part's timing can support: (divs, jitter in s, note-end resolution).

    A singer drifting 90 ms around the beat can't be heard (or read) as playing 16ths: subdivisions
    finer than about two jitter widths are noise, so they're not offered, and note ends round as coarsely.
    """
    spb_med = float(np.median([spb(b) for b in range(0, max(n_beats, 1), max(1, n_beats // 64))]))
    sigma = estimate_jitter(onsets, spb_med, spec)
    divs = tuple(d for d in spec.divs if d == 1 or spb_med / d >= RESOLVE * sigma)
    plain = max(d for d in divs if not Window(0, 1, d, spec.compound).cross)
    return divs, sigma, max(spec.end_res, Fraction(1, plain))


def choose_windows(onsets: np.ndarray, n_beats: int, spec: GridSpec, beats_per_bar: int,
                   spb: Callable[[float], float],
                   resolved: tuple[tuple[int, ...], float, Fraction] | None = None) -> list[Window]:
    """Pick the best subdivision for every beat (or pair of beats) of one part."""
    onsets = np.sort(np.asarray(onsets, float))
    by_beat = [onsets[(onsets >= b) & (onsets < b + 1)] - b for b in range(n_beats)]

    def per_beat(sigma: float) -> tuple[list[int], list[float]]:
        chosen, costs_ = [], []
        for b, pos in enumerate(by_beat):
            if len(pos) == 0:
                chosen.append(1)
                costs_.append(0.0)
                continue
            costs = {d: _cost(pos, spb(b), 1, d, sigma) + spec.penalty[d] for d in divs}
            d = min(costs, key=costs.get)
            chosen.append(d)
            costs_.append(costs[d])
        return chosen, costs_

    divs, sigma, _ = resolved or resolvable(onsets, n_beats, spec, spb)
    best_div, best_cost = per_beat(sigma)
    windows: list[Window] = []
    b = 0
    while b < n_beats:
        if spec.q3 and 3 in divs and beats_per_bar in (2, 4) and b % 2 == 0 and b + 1 < n_beats:
            pos = np.r_[by_beat[b], by_beat[b + 1] + 1]
            if len(pos) >= 2 and len(pos) <= 4:
                cq = _cost(pos, spb(b), 2, 3, sigma) + Q3_PENALTY
                if cq < best_cost[b] + best_cost[b + 1] - 0.5:
                    windows.append(Window(b, 2, 3))
                    b += 2
                    continue
        windows.append(Window(b, 1, best_div[b], spec.compound))
        b += 1
    return windows


class Quantizer:
    """Quantizes onsets/ends of one part given its chosen windows."""

    def __init__(self, windows: list[Window], spec: GridSpec, end_res: Fraction | None = None):
        self.windows = windows
        self.spec = spec
        self.end_res = end_res or spec.end_res
        self.by_beat: dict[int, Window] = {}
        self.has_onsets: set[int] = set()
        for w in windows:
            for k in range(w.start, w.end):
                self.by_beat[k] = w

    def window_at(self, x: float) -> Window:
        b = int(np.floor(x))
        return self.by_beat.get(b, Window(b, 1, 1, self.spec.compound))

    def onset(self, x: float) -> Fraction:
        w = self.window_at(x)
        k = int(np.clip(round((x - w.start) / float(w.step)), 0, w.div))
        return w.start + k * w.step

    def end(self, x: float, start_q: Fraction) -> Fraction:
        w = self.window_at(x)
        if w.cross:
            step = w.step
        elif w.div > 1:
            step = min(w.step, self.end_res)
        else:
            step = self.end_res
        q = Fraction(round(Fraction(x).limit_denominator(10000) / step)) * step
        if q <= start_q:
            # minimum length: one grid step of the window the note starts in (stays inside it)
            ws = self.window_at(float(start_q))
            q = start_q + (ws.step if ws.cross else min(ws.step, self.end_res))
            q = min(q, Fraction(ws.end))
        return q


def cluster_onsets(times_beats: np.ndarray, spb: Callable[[float], float], tol_s: float = 0.035):
    """Group near-simultaneous onsets (chords, flams) -> list of (cluster_time, [indices])."""
    order = np.argsort(times_beats)
    clusters: list[list[int]] = []
    for i in order:
        if clusters and (times_beats[i] - times_beats[clusters[-1][0]]) * spb(times_beats[i]) < tol_s:
            clusters[-1].append(int(i))
        else:
            clusters.append([int(i)])
    return [(float(np.median(times_beats[c])), c) for c in clusters]


# --------------------------------------------------------------------------------------
# Swing
# --------------------------------------------------------------------------------------

def detect_swing(onsets_beats: np.ndarray) -> bool:
    x = np.asarray(onsets_beats, float)
    f = x - np.floor(x)
    near_half = np.sum(np.abs(f - 0.5) < 0.06)
    near_23 = np.sum(np.abs(f - 2 / 3) < 0.06)
    near_13 = np.sum(np.abs(f - 1 / 3) < 0.06)
    return bool(near_23 >= 10 and near_23 > 2 * near_half and near_13 < 0.5 * near_23)


def swing_warp(x: np.ndarray) -> np.ndarray:
    """Performed (long-short) -> notated straight 8ths."""
    x = np.asarray(x, float)
    b = np.floor(x)
    f = x - b
    g = np.where(f <= 2 / 3, f * 0.75, 0.5 + (f - 2 / 3) * 1.5)
    return b + g


# --------------------------------------------------------------------------------------
# Polyrhythms
# --------------------------------------------------------------------------------------

def _tuplet_name(w: Window) -> str:
    if w.compound:
        return {2: "duplets", 4: "dotted-16th quadruplets"}.get(w.div, f"{w.div}-tuplets")
    if w.length == 2:
        return "quarter-note triplets"
    return {3: "8th-note triplets", 6: "16th-note sextuplets"}.get(w.div, f"{w.div}-tuplets")


def _straight_name(w: Window) -> str:
    if w.compound:
        return {3: "8ths", 6: "16ths"}.get(w.div, "time")
    return {2: "straight 8ths", 4: "straight 16ths"}.get(w.div, "straight time")


def detect_polyrhythms(parts: dict[str, tuple[list[Window], list[Fraction]]], beats_per_bar: int,
                       names: dict[str, str], compound: bool = False) -> list[dict]:
    """Two kinds:
    * tuplet vs straight: at the same beat one part plays triplets while another plays straight
      8ths/16ths (3:2, 3:4, 6:4 ...).
    * grouping cross-rhythm: one part repeats an inter-onset interval that doesn't divide the beat
      or bar (dotted-8ths = 4 against 3, dotted quarters = 2 against 3, 2-beat groups in 3/4 = hemiola).
    """
    found: list[dict] = []
    # ---- tuplet vs straight
    tup_at: dict[int, dict[str, Window]] = {}
    straight_at: dict[int, dict[str, Window]] = {}
    for pid, (windows, onsets) in parts.items():
        on = np.array([float(o) for o in onsets])
        for w in windows:
            inside = on[(on >= w.start) & (on < w.end)]
            rel = inside - w.start
            natural = Fraction(1, 3) if compound else Fraction(1, 2)
            if w.cross:
                # a real triplet (or duplet) figure: >=2 onsets off the beat, on tuplet-only grid points
                off_grid = [r for r in rel if (Fraction(r).limit_denominator(48) / w.step).denominator == 1
                            and Fraction(r).limit_denominator(48) % natural != 0]
                need = 4 if w.div == 6 else 2
                if len(off_grid) >= need or (w.length == 2 and len(off_grid) >= 1 and len(inside) >= 2):
                    for k in range(w.start, w.end):
                        tup_at.setdefault(k, {})[pid] = w
            elif w.div >= 2 and not w.cross and np.sum(rel % 1 > 1e-6) >= 1:
                straight_at.setdefault(w.start, {})[pid] = w
    runs: list[dict] = []
    for b in sorted(tup_at):
        tup = tup_at[b]
        straight = {p: w for p, w in straight_at.get(b, {}).items() if p not in tup}
        if not straight:
            continue
        tw = next(iter(tup.values()))
        sw = max(straight.values(), key=lambda w: w.div)
        n_t = tw.div if tw.length == 1 else 3
        n_s = sw.div * tw.length
        g = np.gcd(n_t, n_s)
        ratio = f"{n_t // g}:{n_s // g}" if (n_t // g, n_s // g) != (1, 1) else f"{n_t}:{n_s}"
        tkey = tuple(sorted(tup))
        if runs and runs[-1]["_t"] == tkey and b <= runs[-1]["end"] + 1:
            r = runs[-1]
            r["end"] = max(r["end"], b + tw.length)
            r["_s"] |= set(straight)
            r["_ratios"][ratio] = r["_ratios"].get(ratio, 0) + 1
            r["_desc"].setdefault(ratio, (tw, sw))
        else:
            runs.append({"_t": tkey, "_s": set(straight), "_ratios": {ratio: 1}, "_desc": {ratio: (tw, sw)},
                         "start": b, "end": b + tw.length, "kind": "tuplet"})
    for r in runs:
        ratio = max(r["_ratios"], key=r["_ratios"].get)
        tw, sw = r["_desc"][ratio]
        tparts, sparts = list(r["_t"]), sorted(r["_s"])
        found.append({"start": r["start"], "end": r["end"], "ratio": ratio, "kind": "tuplet",
                      "parts": sorted(set(tparts) | set(sparts)),
                      "label": f"{ratio}: {', '.join(names[p] for p in tparts)} {_tuplet_name(tw)} against "
                               f"{', '.join(names[p] for p in sparts)} in "
                               f"{_straight_name(sw)}"})

    # ---- grouping cross-rhythms
    for pid, (_, onsets) in parts.items():
        on = sorted(set(onsets))
        if len(on) < 5:
            continue
        iois = [on[i + 1] - on[i] for i in range(len(on) - 1)]
        i = 0
        while i < len(iois):
            j = i
            while j + 1 < len(iois) and iois[j + 1] == iois[i]:
                j += 1
            ioi = iois[i]
            count = j - i + 1
            cross = None
            if compound:
                if ioi == Fraction(2, 3) and count >= 5:   # a sung line has the odd quarter-note run
                    cross = ("3:2", "quarter notes across the dotted beats (hemiola)")
            elif beats_per_bar in (2, 4) and ioi == Fraction(3, 4) and count >= 3:
                cross = ("4:3", "dotted-8th grouping (4 notes per 3 beats)")
            elif beats_per_bar in (2, 4) and ioi == Fraction(3, 2) and count >= 3:
                cross = ("2:3", "dotted-quarter grouping (2 notes per 3 beats)")
            elif beats_per_bar == 3 and ioi == 2 and count >= 3:
                cross = ("3:2", "hemiola (2-beat groups across 3/4 bars)")
            if cross:
                found.append({"start": int(np.floor(on[i])), "end": int(np.ceil(on[j + 1])),
                              "ratio": cross[0], "kind": "grouping", "parts": [pid],
                              "label": f"{cross[0]}: {names[pid]} {cross[1]}"})
            i = j + 1

    for f in found:
        f["bar_start"] = f["start"] // beats_per_bar + 1
        f["bar_end"] = (f["end"] - 1) // beats_per_bar + 1
    found.sort(key=lambda f: (f["start"], f["kind"]))
    return found


def frac_list(xs: Iterable[float]) -> list[Fraction]:
    return [Fraction(x).limit_denominator(48) for x in xs]
