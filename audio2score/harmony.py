"""Key detection (Krumhansl-Schmuckler) and beat-synchronous chord recognition (chroma + HMM)."""
from __future__ import annotations

import librosa
import numpy as np

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# quality -> (intervals, template weights, prior penalty, suffix, music21 kind)
QUALITIES = {
    "maj": ((0, 4, 7), (1.0, 0.9, 0.8), 0.00, "", "major"),
    "min": ((0, 3, 7), (1.0, 0.9, 0.8), 0.00, "m", "minor"),
    "7": ((0, 4, 7, 10), (1.0, 0.9, 0.7, 0.75), 0.035, "7", "dominant-seventh"),
    "maj7": ((0, 4, 7, 11), (1.0, 0.9, 0.7, 0.75), 0.04, "maj7", "major-seventh"),
    "min7": ((0, 3, 7, 10), (1.0, 0.9, 0.7, 0.75), 0.035, "m7", "minor-seventh"),
    "dim": ((0, 3, 6), (1.0, 0.9, 0.8), 0.05, "dim", "diminished"),
    "sus4": ((0, 5, 7), (1.0, 0.9, 0.8), 0.06, "sus4", "suspended-fourth"),
}
SIMPLE = {"maj": "maj", "min": "min", "7": "maj", "maj7": "maj", "min7": "min", "dim": "dim", "sus4": "maj"}
SEVENTHS = {"maj": "maj", "min": "min", "7": "7", "maj7": "maj7", "min7": "min7", "dim": "dim", "sus4": "sus4"}

FLAT_KEYS_MAJOR = {5, 10, 3, 8, 1, 6}   # F Bb Eb Ab Db Gb
FLAT_KEYS_MINOR = {2, 7, 0, 5, 10, 3}   # Dm Gm Cm Fm Bbm Ebm


def detect_key(chroma_sum: np.ndarray) -> tuple[int, str]:
    best = (-2.0, 0, "major")
    for tonic in range(12):
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            r = np.corrcoef(chroma_sum, np.roll(prof, tonic))[0, 1]
            if r > best[0]:
                best = (r, tonic, mode)
    return best[1], best[2]


def scale_pcs(tonic: int, mode: str) -> set[int]:
    """Pitch classes a melody in this key normally uses (minor includes both 6ths and 7ths)."""
    steps = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 9, 10, 11)
    return {(tonic + s) % 12 for s in steps}


def uses_flats(tonic: int, mode: str) -> bool:
    return tonic in (FLAT_KEYS_MAJOR if mode == "major" else FLAT_KEYS_MINOR)


def chord_name(root: int, quality: str, flats: bool, bass: int | None = None) -> str:
    names = PC_FLAT if flats else PC_SHARP
    s = names[root] + QUALITIES[quality][3]
    if bass is not None and bass != root:
        s += "/" + names[bass]
    return s


def beat_chroma(y: np.ndarray, sr: int, beat_times: np.ndarray, hop: int = 512) -> np.ndarray:
    """12 x n_beats chroma, one column per beat interval."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36, n_octaves=6)
    frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    frames = np.clip(frames, 0, chroma.shape[1])
    cols = []
    for a, b in zip(frames[:-1], frames[1:]):
        cols.append(np.median(chroma[:, a:max(b, a + 1)], axis=1) if a < chroma.shape[1] else np.zeros(12))
    return np.array(cols).T if cols else np.zeros((12, 0))


def recognize_chords(chroma: np.ndarray, energy: np.ndarray, beats_per_bar: int,
                     bass_pc: np.ndarray | None = None) -> list[dict]:
    """Viterbi decode of a chord HMM over beats. Returns segments {start, end, root, quality}."""
    labels = [(r, q) for q in QUALITIES for r in range(12)]
    T = chroma.shape[1]
    if T == 0:
        return []
    C = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    em = np.zeros((len(labels) + 1, T))
    for i, (r, q) in enumerate(labels):
        iv, w, pen, *_ = QUALITIES[q]
        tpl = np.zeros(12)
        for k, ww in zip(iv, w):
            tpl[(r + k) % 12] = ww
        tpl /= np.linalg.norm(tpl)
        em[i] = tpl @ C - pen
        if bass_pc is not None:
            em[i] += 0.06 * (bass_pc == r)
    quiet = energy < 0.08 * np.percentile(energy, 95)
    em[-1] = np.where(quiet, 1.0, 0.3)       # "no chord"
    logp_em = 18.0 * em
    n = em.shape[0]
    # per-beat transition: chords like to change on downbeats and half-bars
    stay = np.array([0.55 if b % beats_per_bar == 0 else 0.7 if (beats_per_bar == 4 and b % 4 == 2) else 0.92
                     for b in range(T)])
    delta = logp_em[:, 0].copy()
    back = np.zeros((n, T), dtype=int)
    for t in range(1, T):
        ls, lc = np.log(stay[t]), np.log((1 - stay[t]) / (n - 1))
        best_prev = int(np.argmax(delta))
        cand_change = delta[best_prev] + lc
        cand_stay = delta + ls
        use_stay = cand_stay >= cand_change
        back[:, t] = np.where(use_stay, np.arange(n), best_prev)
        delta = np.where(use_stay, cand_stay, cand_change) + logp_em[:, t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    segs: list[dict] = []
    for t, s in enumerate(path):
        if segs and segs[-1]["_s"] == s:
            segs[-1]["end"] = t + 1
        else:
            segs.append({"_s": int(s), "start": t, "end": t + 1})
    out = []
    for sg in segs:
        if sg["_s"] == len(labels):
            continue
        r, q = labels[sg["_s"]]
        out.append({"start": sg["start"], "end": sg["end"], "root": r, "quality": q})
    return out
