"""Monophonic pitch tracking (CREPE or pYIN) and segmentation of the f0 curve into notes.

Segmentation is a note-level autotune: a Viterbi decoder over semitones that only starts a new note
when the pitch settles somewhere new for long enough (relative to the tempo), and that leans towards
the key's scale when a note is sung between two semitones.
"""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks


# a short note counts as a scoop/fall when it is shorter than max(SCOOP_MIN_S, SCOOP_BEATS beats) and its
# pitch never holds still (slower than SCOOP_SLOPE semitones/s) for SCOOP_HOLD_S in a row
SCOOP_MIN_S, SCOOP_BEATS, SCOOP_HOLD_S, SCOOP_SLOPE = 0.25, 0.45, 0.05, 4.0
# a new pitch must hold for about this many beats; a dip this deep (dB) in loudness re-articulates a note
D_MIN_BEATS, DIP_DB = 0.2, 4.0


@dataclass
class Note:
    onset: float      # seconds
    offset: float     # seconds
    midi: int
    vel: float        # 0..1

    def to_list(self):
        return [round(self.onset, 4), round(self.offset, 4), int(self.midi), round(float(self.vel), 3)]


def crepe_available() -> bool:
    try:
        import torchcrepe  # noqa: F401
        return True
    except ImportError:
        return False


def track_f0(y: np.ndarray, sr: int, fmin: float, fmax: float, engine: str = "auto"):
    """Return (times, f0 Hz with NaN when unvoiced, confidence 0..1, frame rms)."""
    if engine in ("auto", "crepe") and crepe_available():
        import torch
        import torchcrepe
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        x = torch.from_numpy(y16).float()[None]
        try:
            f0, per = torchcrepe.predict(x, 16000, 160, max(fmin, 32.0), min(fmax, 1975.0), model="full",
                                         batch_size=512, device=dev, return_periodicity=True)
        except Exception:
            f0, per = torchcrepe.predict(x, 16000, 160, max(fmin, 32.0), min(fmax, 1975.0), model="full",
                                         batch_size=512, device="cpu", return_periodicity=True)
        per = torchcrepe.filter.median(per, 3)
        f0 = f0[0].cpu().numpy().astype(float)
        conf = per[0].cpu().numpy().astype(float)
        hop_s = 0.01
        times = np.arange(len(f0)) * hop_s
        f0[conf < 0.35] = np.nan
    else:
        hop = 256
        frame = 4096 if fmin < 60 else 2048
        f0, vflag, vprob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=hop)
        conf = np.nan_to_num(vprob)
        f0 = np.where(vflag, f0, np.nan)
        hop_s = hop / sr
        times = np.arange(len(f0)) * hop_s
    # frame energy on the same time base
    r = librosa.feature.rms(y=y, frame_length=2048, hop_length=256)[0]
    r_t = librosa.frames_to_time(np.arange(len(r)), sr=sr, hop_length=256)
    energy = np.interp(times, r_t, r)
    return times, f0, conf, energy


def _tuning(m: np.ndarray) -> float:
    """Global tuning offset in semitones (circular mean of the fractional parts, so +-0.5 doesn't wrap)."""
    ang = 2 * np.pi * (m - np.round(m))
    return float(np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi))


def _phrase_offsets(m: np.ndarray, runs: list[tuple[int, int]], hop_s: float, scale: set[int],
                    max_shift: float = 0.8, follow: float = 0.08, centre: float = 0.03) -> np.ndarray:
    """Per-phrase tuning shift (semitones) for a voice whose reference drifts between breaths.

    For each phrase (voiced runs less than 0.35 s apart), pick the shift that puts its held notes on the
    key's scale, preferring shifts close to the previous phrase's and to zero. Unlike averaging how far
    notes sit from the semitone grid, this can tell a phrase sung 0.6 sharp from one sung 0.4 flat.
    """
    off = np.zeros(len(m))
    phrases: list[list[int]] = []
    for a, b in runs:
        if phrases and (a - phrases[-1][1]) * hop_s < 0.35:
            phrases[-1][1] = b
        else:
            phrases.append([a, b])
    deltas = np.arange(-max_shift, max_shift + 1e-9, 0.02)
    sc = np.array(sorted(scale), float)
    prev = 0.0
    for a, b in phrases:
        x = m[a:b]
        ok = np.isfinite(x)
        g = np.full(len(x), np.inf)
        if ok.sum() > 2:
            g[ok] = np.abs(np.gradient(np.where(ok, x, np.nanmedian(x)), hop_s))[ok]
        p = x[ok & (g < 4.0)]
        if len(p) < 15:
            off[a:b] = prev
            continue
        pc = (p[None, :] - deltas[:, None]) % 12
        dist = np.abs((pc[..., None] - sc + 6) % 12 - 6).min(axis=-1)
        cost = np.mean(np.minimum(dist, 0.5) ** 2, axis=1) + follow * (deltas - prev) ** 2 + centre * deltas ** 2
        prev = float(deltas[int(np.argmin(cost))])
        off[a:b] = prev
    return off


def _viterbi_notes(x: np.ndarray, scale: set[int] | None, switch_cost: float, sigma: float = 0.45,
                   cap: float = 9.0, off_key: float = 0.6, weight: np.ndarray | None = None) -> np.ndarray:
    """Most likely semitone for every frame of one phrase ("note-level autotune").

    Emission: squared distance (in sigmas, capped) from the frame's pitch to the semitone, plus a small
    penalty for notes outside the key. Changing note costs `switch_cost`, so wobbles shorter than about
    2*switch_cost/cost-per-frame (vibrato, scoops, slides, drift) are absorbed into the held note.
    """
    lo, hi = int(np.floor(np.nanmin(x))) - 1, int(np.ceil(np.nanmax(x))) + 1
    states = np.arange(lo, hi + 1)
    em = np.minimum(((x[:, None] - states[None, :]) / sigma) ** 2, cap)
    if scale:
        em = em + off_key * np.array([(s % 12) not in scale for s in states], float)[None, :]
    if weight is not None:
        em = em * weight[:, None]
    T, S = em.shape
    cost = em[0].copy()
    back = np.zeros((T, S), dtype=np.int32)
    for t in range(1, T):
        j = int(np.argmin(cost))
        switch = cost[j] + switch_cost
        stay = cost <= switch
        back[t] = np.where(stay, np.arange(S), j)
        cost = np.where(stay, cost, switch) + em[t]
    path = np.empty(T, dtype=np.int32)
    path[-1] = int(np.argmin(cost))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return states[path]


def segment_notes(times, f0, energy, y: np.ndarray, sr: int, spb: float = 0.5,
                  scale: set[int] | None = None, min_dur: float = 0.06) -> list[Note]:
    """Turn an f0 curve into notes the way a listener hears them.

    spb: seconds per beat (the note-change cost scales with it: a new note must last about a fifth of a
    beat, so 16ths survive but scoops and vibrato swings don't). scale: pitch classes of the key, used
    to settle notes sung between two semitones.
    """
    hop_s = float(times[1] - times[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        midi = 69 + 12 * np.log2(f0 / 440.0)
    gate = energy > 0.04 * np.percentile(energy, 98)
    voiced = np.isfinite(midi) & gate
    if voiced.sum() < 5:
        return []
    m = midi - _tuning(midi[voiced])
    m = np.where(voiced, m, np.nan)

    # phrases: voiced runs, bridging consonant gaps up to 80 ms (remembered as possible note splits)
    bridge = max(1, int(round(0.08 / hop_s)))
    idx = np.flatnonzero(voiced)
    runs, gaps = [], []
    a = prev = idx[0]
    for i in idx[1:]:
        if i - prev > bridge + 1:
            runs.append((a, prev + 1))
            a = i
        elif i - prev > 1:
            gaps.append((prev + 1, i))
        prev = i
    runs.append((a, prev + 1))
    if scale:   # follow a singer's drifting tuning, phrase by phrase, using the key
        m = m - _phrase_offsets(m, runs, hop_s, scale)

    d_min = float(np.clip(D_MIN_BEATS * spb, 0.07, 0.16))    # shortest note worth a new pitch
    per_frame = (1.0 / 0.45) ** 2                            # cost of being a semitone off for a frame
    switch_cost = 0.5 * per_frame * d_min / hop_s

    # re-articulations on the same pitch: onsets with an energy dip, or a consonant gap
    onset_times = librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, units="time", backtrack=False, delta=0.12)
    r_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=128)[0]
    r_t = librosa.frames_to_time(np.arange(len(r_frames)), sr=sr, hop_length=128)

    def rms_between(a, b):
        sel = (r_t >= a) & (r_t < b)
        return r_frames[sel] if sel.any() else np.array([0.0])

    # consonants between syllables show up as dips in loudness: the place to split a repeated pitch
    r_short = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]   # ~23 ms: keeps short dips
    env_db = 20 * np.log10(uniform_filter1d(r_short, 3) + 1e-6)
    dips, _ = find_peaks(-env_db, prominence=DIP_DB, wlen=int(0.3 / (r_t[1] - r_t[0])))
    dip_cuts = librosa.frames_to_time(dips, sr=sr, hop_length=128)

    gap_cuts = np.array([times[g1] for g0, g1 in gaps if (g1 - g0) * hop_s >= 0.025])   # where the voice resumes

    notes: list[Note] = []
    holds: list[float] = []   # longest stretch (s) in each note where the pitch holds still
    for a, b in runs:
        seg = m[a:b].copy()
        ok = np.isfinite(seg)
        if ok.sum() < 3:
            continue
        seg[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), seg[ok])
        seg = median_filter(seg, size=min(5, len(seg)), mode="nearest")
        # frames where the pitch is moving fast (slides, scoops, vibrato swings) say little about which
        # note is meant: they count less, so a glide through 62-63-64 doesn't become three notes
        k = max(1, int(round(0.03 / hop_s)))
        slope = np.abs(np.gradient(seg, hop_s)) if len(seg) > 2 else np.zeros(len(seg))
        slope = uniform_filter1d(slope, size=2 * k + 1, mode="nearest")
        weight = 1.0 / (1.0 + (slope / 8.0) ** 2)
        path = _viterbi_notes(seg, scale, switch_cost, weight=weight)
        still = (np.abs(np.gradient(seg, hop_s)) if len(seg) > 2 else np.zeros(len(seg))) < SCOOP_SLOPE
        bounds = [0] + [k for k in range(1, len(path)) if path[k] != path[k - 1]] + [len(path)]
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            on, off = float(times[a + s0]), float(times[a + s1 - 1] + hop_s)
            if off - on < min_dur:
                continue
            cuts = [on]
            cand = np.concatenate([gap_cuts, dip_cuts, onset_times])
            sure = set(gap_cuts.tolist()) | set(dip_cuts.tolist())
            gap = max(0.08, d_min)
            for t in np.sort(cand[(cand > on + gap) & (cand < off - gap)]):
                if t - cuts[-1] < gap:
                    continue
                if t in sure or rms_between(t - 0.06, t).min() < 0.7 * rms_between(t, t + 0.06).max():
                    cuts.append(float(t))
            cuts.append(off)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if c1 - c0 >= min_dur:
                    notes.append(Note(c0, c1, int(path[s0]), float(np.mean(rms_between(c0, c1)))))
                    i0 = int(round((c0 - times[a]) / hop_s))
                    i1 = max(i0 + 1, int(round((c1 - times[a]) / hop_s)))
                    run = best = 0
                    for v in still[i0:i1]:
                        run = run + 1 if v else 0
                        best = max(best, run)
                    holds.append(best * hop_s)
    # Slivers, and short notes whose pitch never settles (a scoop up to a note, a fall off the end of
    # one), join the touching neighbour closest in pitch: usually the note the scoop leads into.
    short = max(SCOOP_MIN_S, SCOOP_BEATS * spb)
    out: list[Note] = []
    for i, n in enumerate(notes):
        dur = n.offset - n.onset
        if dur < 0.6 * d_min or (dur < short and holds[i] < SCOOP_HOLD_S):
            prv = out[-1] if out and abs(out[-1].offset - n.onset) < 0.03 else None
            nxt = notes[i + 1] if i + 1 < len(notes) and abs(notes[i + 1].onset - n.offset) < 0.03 else None
            if nxt is not None and (prv is None or abs(nxt.midi - n.midi) <= abs(prv.midi - n.midi)):
                nxt.onset = n.onset
                continue
            if prv is not None:
                prv.offset = n.offset
                continue
        out.append(n)
    if out:
        vmax = max(nt.vel for nt in out) or 1.0
        for nt in out:
            nt.vel = float(np.sqrt(nt.vel / vmax))
    return out


def transcribe_mono(y: np.ndarray, sr: int, fmin: float, fmax: float, engine: str = "auto",
                    min_dur: float = 0.06, spb: float = 0.5, scale: set[int] | None = None) -> list[Note]:
    times, f0, conf, energy = track_f0(y, sr, fmin, fmax, engine)
    return segment_notes(times, f0, energy, y, sr, spb=spb, scale=scale, min_dur=min_dur)
