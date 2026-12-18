"""Monophonic pitch tracking (CREPE or pYIN) and segmentation of the f0 curve into notes."""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import median_filter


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
                                         batch_size=2048, device=dev, return_periodicity=True)
        except Exception:
            f0, per = torchcrepe.predict(x, 16000, 160, max(fmin, 32.0), min(fmax, 1975.0), model="full",
                                         batch_size=2048, device="cpu", return_periodicity=True)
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


def f0_to_notes(times, f0, energy, y: np.ndarray, sr: int, min_dur: float = 0.07,
                split_on_onsets: bool = True) -> list[Note]:
    hop_s = float(times[1] - times[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        midi = 69 + 12 * np.log2(f0 / 440.0)
    gate = energy > 0.04 * np.percentile(energy, 98)
    voiced = np.isfinite(midi) & gate
    if voiced.sum() < 5:
        return []
    tuning = float(np.median((midi - np.round(midi))[voiced]))
    m = midi - tuning
    k = max(2, int(round(0.045 / hop_s)))
    segs: list[tuple[int, int]] = []  # frame ranges of stable pitch
    n = len(m)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        seg = median_filter(m[i:j], size=min(5, j - i), mode="nearest")
        q = np.round(seg)
        start, cur, pend = 0, q[0], None
        for t in range(1, len(q)):
            if q[t] == cur:
                pend = None
                continue
            if pend is None or q[t] != q[pend]:
                pend = t
            if t - pend + 1 >= k:
                segs.append((i + start, i + pend))
                start, cur, pend = pend, q[pend], None
        segs.append((i + start, j))
        i = j

    # re-articulations (same pitch repeated) via onsets with an energy dip
    onset_times = np.array([])
    if split_on_onsets:
        onset_times = librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, units="time", backtrack=False,
                                                 delta=0.12)
    r_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=128)[0]
    r_t = librosa.frames_to_time(np.arange(len(r_frames)), sr=sr, hop_length=128)

    def rms_between(a, b):
        sel = (r_t >= a) & (r_t < b)
        return r_frames[sel] if sel.any() else np.array([0.0])

    notes: list[Note] = []
    for a, b in segs:
        on, off = float(times[a]), float(times[b - 1] + hop_s)
        if off - on < min_dur:
            continue
        pitch = int(np.round(np.median(m[a:b])))
        cuts = [on]
        for t in onset_times[(onset_times > on + 0.09) & (onset_times < off - 0.09)]:
            if rms_between(t - 0.06, t).min() < 0.7 * rms_between(t, t + 0.06).max():
                cuts.append(float(t))
        cuts.append(off)
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e - s >= min_dur:
                notes.append(Note(s, e, pitch, float(np.mean(rms_between(s, e)))))
    if notes:
        vmax = max(nt.vel for nt in notes) or 1.0
        for nt in notes:
            nt.vel = float(np.sqrt(nt.vel / vmax))
    return notes


def transcribe_mono(y: np.ndarray, sr: int, fmin: float, fmax: float, engine: str = "auto",
                    min_dur: float = 0.07) -> list[Note]:
    times, f0, conf, energy = track_f0(y, sr, fmin, fmax, engine)
    return f0_to_notes(times, f0, energy, y, sr, min_dur=min_dur)
