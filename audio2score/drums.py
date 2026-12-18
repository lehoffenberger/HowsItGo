"""Drum transcription with semi-adaptive non-negative matrix factorization (NMF).

The drum spectrogram V (bands x time) is factored as V ~ W H. W holds one spectral template per
drum (kick / snare / hi-hat) that starts from a generic shape and is allowed to adapt to this kit,
plus a few free components that soak up bleed from other instruments. Peaks in each row of H
(the activation over time) are the hits; their heights give velocities (ghost notes vs accents).
"""
from __future__ import annotations

import librosa
import numpy as np

DRUMS = ("kick", "snare", "hat")


def _band_matrix(sr: int, n_fft: int, n_bands: int = 48, fmin: float = 30.0):
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    edges = np.geomspace(fmin, sr / 2 * 0.98, n_bands + 1)
    M = np.zeros((n_bands, len(freqs)))
    for b in range(n_bands):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not sel.any():
            sel = np.argmin(np.abs(freqs - np.sqrt(edges[b] * edges[b + 1])))
        M[b, sel] = 1.0
    centers = np.sqrt(edges[:-1] * edges[1:])
    return M, centers


def _templates(centers: np.ndarray) -> np.ndarray:
    lf = np.log2(centers)
    g = lambda f0, w: np.exp(-0.5 * ((lf - np.log2(f0)) / w) ** 2)  # noqa: E731
    kick = g(60, 0.6) + 0.04 * g(3500, 0.8)
    snare = 0.55 * g(200, 0.5) + 0.8 * g(2500, 1.3) + 0.3 * g(7000, 0.7)
    hat = g(9000, 0.6) + 0.35 * g(5000, 0.6)
    W = np.stack([kick, snare, hat], axis=1) + 1e-3
    return W / W.sum(0, keepdims=True)


def transcribe_drums(y: np.ndarray, sr: int, n_free: int = 2, iters: int = 60) -> list[dict]:
    n_fft, hop = 1024, 256
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    M, centers = _band_matrix(sr, n_fft)
    V = M @ S + 1e-9
    W0 = _templates(centers)
    rng = np.random.default_rng(0)
    W = np.hstack([W0, rng.random((V.shape[0], n_free)) + 0.1])
    W /= W.sum(0, keepdims=True)
    H = rng.random((W.shape[1], V.shape[1])) * V.mean() + 1e-6
    ones = np.ones_like(V)
    for it in range(iters):
        WH = W @ H + 1e-9
        H *= (W.T @ (V / WH)) / (W.T @ ones + 1e-9)
        WH = W @ H + 1e-9
        W_new = W * ((V / WH) @ H.T) / (ones @ H.T + 1e-9)
        W_new /= W_new.sum(0, keepdims=True) + 1e-12
        alpha = min(0.6, it / iters)  # drum templates may adapt, but only partly
        W[:, :3] = (1 - alpha) * W0 + alpha * W_new[:, :3]
        W[:, 3:] = W_new[:, 3:]
        W /= W.sum(0, keepdims=True)

    times = librosa.frames_to_time(np.arange(H.shape[1]), sr=sr, hop_length=hop)
    hits: list[dict] = []
    fps = sr / hop
    for k, name in enumerate(DRUMS):
        h = H[k]
        # onset novelty of the activation (rise), so sustained cymbals don't retrigger
        nov = np.maximum(np.diff(h, prepend=h[0]), 0)
        if not (nov > 0).any():
            continue
        nov = nov / np.percentile(nov[nov > 0], 99)
        peaks = librosa.util.peak_pick(nov, pre_max=3, post_max=3, pre_avg=int(0.1 * fps), post_avg=int(0.1 * fps),
                                       delta=0.02, wait=int(0.05 * fps))
        if len(peaks) == 0:
            continue
        # threshold relative to a *typical* strong hit of this drum, not the loudest outlier
        typical = np.percentile(nov[peaks], 75)
        thr = (0.22 if name != "hat" else 0.18) * typical
        found = []
        for p in peaks:
            if nov[p] < thr:
                continue
            seg = h[p:p + int(0.03 * fps) + 1]
            found.append((p, float(seg.max())))
        if not found:
            continue
        level_ref = float(np.percentile([a for _, a in found], 90)) or 1.0
        for p, amp in found:
            vel = float(np.clip(amp / level_ref, 0.05, 1.0))
            kind = name
            if name == "hat":
                later = h[min(len(h) - 1, p + int(0.3 * fps))]
                if later > 0.45 * amp and vel > 0.6:
                    kind = "crash"
            hits.append({"t": float(times[p]), "drum": kind, "vel": vel, "amp": amp})
    hits.sort(key=lambda d: d["t"])
    return _suppress_leakage(hits)


def _suppress_leakage(hits: list[dict], window: float = 0.04) -> list[dict]:
    """A weak hit on one drum at the same instant as a much stronger hit on another is usually
    cross-talk between NMF templates (e.g. kick energy leaking into the snare row)."""
    keep = []
    for i, h in enumerate(hits):
        leak = False
        if h["vel"] < 0.5:
            for j in range(max(0, i - 6), min(len(hits), i + 7)):
                o = hits[j]
                if o is not h and o["drum"] != h["drum"] and abs(o["t"] - h["t"]) < window and o["amp"] > 2.0 * h["amp"]:
                    leak = True
                    break
        if not leak:
            keep.append(h)
    return keep
