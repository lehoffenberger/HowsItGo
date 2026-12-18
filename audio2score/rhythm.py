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


@dataclass
class BeatGrid:
    times: np.ndarray  # time (s) of score beats 0..N; beat 0 is the first downbeat
    beats_per_bar: int
    bpm: float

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

    def spb(self, b: float) -> float:
        """Seconds per beat around score beat b."""
        i = int(np.clip(np.floor(b), 0, len(self.times) - 2))
        return float(self.times[i + 1] - self.times[i])

    def to_dict(self) -> dict:
        return {"times": [round(float(x), 4) for x in self.times],
                "beats_per_bar": self.beats_per_bar, "bpm": round(self.bpm, 2)}

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        return cls(np.asarray(d["times"], float), int(d["beats_per_bar"]), float(d["bpm"]))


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


def estimate_grid(y_mix: np.ndarray, sr: int, first_onset: float, y_low: np.ndarray | None = None,
                  y_harm: np.ndarray | None = None, hop: int = 512, meter: int | None = None,
                  log: Callable[[str], None] = lambda s: None) -> BeatGrid:
    """Beat tracking + meter (3 vs 4) + downbeat phase, extended to cover the whole clip."""
    duration = len(y_mix) / sr
    oenv = librosa.onset.onset_strength(y=y_mix, sr=sr, hop_length=hop, aggregate=np.median)
    tempo, frames = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, trim=False)
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    if len(beats) < 6:
        step = 60.0 / tempo
        beats = np.arange(max(first_onset, 0.0), duration + step, step)
    beats = _regularize(beats)

    # --- meter and downbeat phase: low-frequency onsets + harmonic change tend to land on "1"
    low_env = librosa.onset.onset_strength(y=y_low if y_low is not None else y_mix, sr=sr,
                                           hop_length=hop, fmax=220, n_mels=24)
    bf = librosa.time_to_frames(beats, sr=sr, hop_length=hop)
    low_at = np.array([low_env[max(0, f - 2):f + 3].max() if f < len(low_env) else 0.0 for f in bf])
    chroma = librosa.feature.chroma_cqt(y=y_harm if y_harm is not None else y_mix, sr=sr, hop_length=hop)
    seg = np.stack([chroma[:, bf[i]:max(bf[i] + 1, bf[i + 1] if i + 1 < len(bf) else bf[i] + 4)].mean(1)
                    for i in range(len(bf))], axis=1)
    seg = seg / (np.linalg.norm(seg, axis=0, keepdims=True) + 1e-9)
    change = np.r_[0.0, 1.0 - np.sum(seg[:, 1:] * seg[:, :-1], axis=0)]
    d = _zscore(low_at) + _zscore(change)

    def best(m: int) -> tuple[float, int]:
        scores = [d[p::m].mean() if len(d[p::m]) else -9 for p in range(m)]
        p = int(np.argmax(scores))
        return float(scores[p] - d.mean()), p

    s4, p4 = best(4)
    s3, p3 = best(3)
    s2, _ = best(2)
    # duple music also alternates strong/weak every 2 beats; triple music cannot
    if meter in (3, 4):
        phase = p3 if meter == 3 else p4
    else:
        meter, phase = (3, p3) if (s3 > 1.4 * max(s4, s2) and s3 > 0.5) else (4, p4)
    log(f"tempo ~{60 / np.median(np.diff(beats)):.1f} bpm, meter {meter}/4 (scores 4:{s4:.2f} 3:{s3:.2f} 2:{s2:.2f})")

    # --- extend the grid before the first and after the last beat
    step0 = float(np.median(np.diff(beats[:9])))
    step1 = float(np.median(np.diff(beats[-9:])))
    pre = []
    t = beats[0] - step0
    while t > min(0.0, first_onset) - 2 * meter * step0:
        pre.insert(0, t)
        t -= step0
    post = []
    t = beats[-1] + step1
    while t < duration + 2 * meter * step1:
        post.append(t)
        t += step1
    times = np.r_[pre, beats, post]
    n_pre = len(pre)
    downbeats = [k for k in range(len(times)) if (k - n_pre - phase) % meter == 0]
    tol = 0.15 * step0
    origin = max([k for k in downbeats if times[k] <= first_onset + tol] or [downbeats[0]])
    times = times[origin:]
    bpm = 60.0 / float(np.median(np.diff(beats)))
    return BeatGrid(times=times, beats_per_bar=meter, bpm=bpm)


def calibrate_phase(grid: BeatGrid, onset_times: np.ndarray, log: Callable[[str], None] = lambda s: None) -> BeatGrid:
    """Beat trackers place beats at onset-envelope peaks, which lag the true attacks by a few tens
    of ms. Shift the grid so percussive/bass attacks sit on the 8th-note grid on average."""
    if len(onset_times) < 8:
        return grid
    total = 0.0
    for _ in range(3):
        b = grid.to_beats(onset_times)
        dev = b - np.round(b * 2) / 2
        dev = dev[np.abs(dev) < 0.2]
        if len(dev) < 8:
            break
        shift = float(np.median(dev)) * float(np.median(np.diff(grid.times)))
        if abs(shift) < 0.002:
            break
        grid = BeatGrid(grid.times + shift, grid.beats_per_bar, grid.bpm)
        total += shift
    log(f"grid phase calibrated by {total * 1000:+.0f} ms")
    return grid


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------

SIGMA = 0.035          # s: typical human timing jitter
COLLIDE = 6.0          # cost for two distinct onsets snapping to the same grid point
PENALTY = {1: 0.0, 2: 0.3, 4: 0.9, 8: 3.5, 3: 1.6, 6: 4.5}
Q3_PENALTY = 2.4       # quarter-note triplets across two beats


@dataclass(frozen=True)
class Window:
    start: int   # first beat
    length: int  # beats (1, or 2 for quarter-note triplets)
    div: int     # grid points per window

    @property
    def step(self) -> Fraction:
        return Fraction(self.length, self.div)

    @property
    def tuplet(self) -> bool:
        return self.div % 3 == 0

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


GRIDS = {
    "master": GridSpec((1, 2, 4, 8, 3, 6), True, Fraction(1, 4)),
    "hard": GridSpec((1, 2, 4, 3), True, Fraction(1, 4)),
    "medium": GridSpec((1, 2), False, Fraction(1, 2)),
    "easy": GridSpec((1,), False, Fraction(1)),
    "beginner": GridSpec((1,), False, Fraction(1)),
}


def _cost(pos: np.ndarray, spb: float, length: int, div: int) -> float:
    step = length / div
    k = np.clip(np.round(pos / step), 0, div)
    dev = (pos - k * step) * spb
    c = float(np.minimum((dev / SIGMA) ** 2, 9.0).sum())
    _, counts = np.unique(k, return_counts=True)
    return c + COLLIDE * float((counts - 1).sum())


def choose_windows(onsets: np.ndarray, n_beats: int, spec: GridSpec, beats_per_bar: int,
                   spb: Callable[[float], float]) -> list[Window]:
    """Pick the best subdivision for every beat (or pair of beats) of one part."""
    onsets = np.sort(np.asarray(onsets, float))
    by_beat = [onsets[(onsets >= b) & (onsets < b + 1)] - b for b in range(n_beats)]
    best_div, best_cost = [], []
    for b, pos in enumerate(by_beat):
        if len(pos) == 0:
            best_div.append(1)
            best_cost.append(0.0)
            continue
        costs = {d: _cost(pos, spb(b), 1, d) + PENALTY[d] for d in spec.divs}
        d = min(costs, key=costs.get)
        best_div.append(d)
        best_cost.append(costs[d])
    windows: list[Window] = []
    b = 0
    while b < n_beats:
        if spec.q3 and beats_per_bar in (2, 4) and b % 2 == 0 and b + 1 < n_beats:
            pos = np.r_[by_beat[b], by_beat[b + 1] + 1]
            if len(pos) >= 2 and len(pos) <= 4:
                cq = _cost(pos, spb(b), 2, 3) + Q3_PENALTY
                if cq < best_cost[b] + best_cost[b + 1] - 0.5:
                    windows.append(Window(b, 2, 3))
                    b += 2
                    continue
        windows.append(Window(b, 1, best_div[b]))
        b += 1
    return windows


class Quantizer:
    """Quantizes onsets/ends of one part given its chosen windows."""

    def __init__(self, windows: list[Window], spec: GridSpec):
        self.windows = windows
        self.spec = spec
        self.by_beat: dict[int, Window] = {}
        self.has_onsets: set[int] = set()
        for w in windows:
            for k in range(w.start, w.end):
                self.by_beat[k] = w

    def window_at(self, x: float) -> Window:
        b = int(np.floor(x))
        return self.by_beat.get(b, Window(b, 1, 1))

    def onset(self, x: float) -> Fraction:
        w = self.window_at(x)
        k = int(np.clip(round((x - w.start) / float(w.step)), 0, w.div))
        return w.start + k * w.step

    def end(self, x: float, start_q: Fraction) -> Fraction:
        w = self.window_at(x)
        if w.tuplet:
            step = w.step
        elif w.div > 1:
            step = min(w.step, self.spec.end_res)
        else:
            step = self.spec.end_res
        q = Fraction(round(Fraction(x).limit_denominator(10000) / step)) * step
        if q <= start_q:
            # minimum length: one grid step of the window the note starts in (stays inside it)
            ws = self.window_at(float(start_q))
            q = start_q + (ws.step if ws.tuplet else min(ws.step, self.spec.end_res))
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
    if w.length == 2:
        return "quarter-note triplets"
    return {3: "8th-note triplets", 6: "16th-note sextuplets"}.get(w.div, f"{w.div}-tuplets")


def detect_polyrhythms(parts: dict[str, tuple[list[Window], list[Fraction]]], beats_per_bar: int,
                       names: dict[str, str]) -> list[dict]:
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
            if w.tuplet:
                # a real triplet figure: >=2 onsets off the beat, on tuplet-only grid points
                off_grid = [r for r in rel if (Fraction(r).limit_denominator(48) / w.step).denominator == 1
                            and Fraction(r).limit_denominator(48) % Fraction(1, 2) != 0]
                need = 4 if w.div == 6 else 2
                if len(off_grid) >= need or (w.length == 2 and len(off_grid) >= 1 and len(inside) >= 2):
                    for k in range(w.start, w.end):
                        tup_at.setdefault(k, {})[pid] = w
            elif w.div >= 2 and np.sum(rel % 1 > 1e-6) >= 1:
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
                               f"{', '.join(names[p] for p in sparts)} in straight "
                               f"{'8ths' if sw.div == 2 else '16ths' if sw.div == 4 else 'time'}"})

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
            if beats_per_bar in (2, 4) and ioi == Fraction(3, 4) and count >= 3:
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
