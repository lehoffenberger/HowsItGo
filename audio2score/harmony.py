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


# A transcribed accompaniment with more than this share of its sound outside the key is taken to be
# genuinely chromatic (ragtime, jazz, a band arrangement with passing chords), so it isn't locked.
CHROMATIC_SHARE = 0.12


def auto_key_lock(tonic: int, mode: str, engines: dict, acc: list) -> bool:
    """Should stray notes be pulled into the key? Yes, unless a reliable accompaniment transcription
    says the music itself is chromatic. Voice memos and pop songs are nearly always diatonic, and an
    out-of-key note in them is far more often a pitch-tracking slip (or a singer between two notes)."""
    if engines.get("accompaniment") != "basic-pitch" or not acc:
        return True   # the signal-processing fallback makes too many semitone slips to judge by
    scale = scale_pcs(tonic, mode)
    total = sum(n[1] - n[0] for n in acc)
    off = sum(n[1] - n[0] for n in acc if n[2] % 12 not in scale)
    return off <= CHROMATIC_SHARE * total


def key_locked(analysis: dict) -> bool:
    lock = analysis.get("key_lock")
    if lock is None:
        lock = analysis.get("key_lock_auto")
    if lock is None:   # analyses made before key locking existed
        k = analysis["key"]
        lock = auto_key_lock(k["tonic"], k["mode"], analysis["engines"], analysis["parts"]["chords"])
    return bool(lock)


def lock_scale(analysis: dict) -> set[int] | None:
    k = analysis["key"]
    return scale_pcs(k["tonic"], k["mode"]) if key_locked(analysis) else None


def lock_pitch(midi: int, scale: set[int], context: float | None = None, chord_tone=None) -> int:
    """The scale tone a stray (out-of-key) note most likely meant: a neighbour a semitone away (two if
    need be) that belongs to the current chord, else the one nearer the surrounding notes, else below."""
    if midi % 12 in scale:
        return midi
    for d in (1, 2):
        cands = [m for m in (midi - d, midi + d) if m % 12 in scale]
        if not cands:
            continue
        if len(cands) == 1:
            return cands[0]
        if chord_tone is not None:
            tones = [m for m in cands if chord_tone(m)]
            if len(tones) == 1:
                return tones[0]
        if context is not None and abs(cands[0] - context) != abs(cands[1] - context):
            return min(cands, key=lambda m: abs(m - context))
        return cands[0]
    return midi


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


HF_HOP = 2048   # frames of the stored harmony curve (analysis.json), ~93 ms at 22.05 kHz


def harmony_frames(y: np.ndarray, sr: int, hop: int = 512, y_low: np.ndarray | None = None) -> dict:
    """Chroma and loudness at a coarse fixed rate, stored with the analysis so chords can be
    re-read on another beat grid (meter corrections) without the audio. With y_low, also a chroma of
    the low register (C1-B2) alone: the bass note is what tells C from Am and Am from F."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36, n_octaves=6)
    k = HF_HOP // hop
    n = chroma.shape[1] // k
    blocks = np.median(chroma[:, :n * k].reshape(12, n, k), axis=2) if n else np.zeros((12, 0))
    rms = np.array([float(np.sqrt(np.mean(y[i * HF_HOP:(i + 1) * HF_HOP] ** 2))) if i * HF_HOP < len(y) else 0.0
                    for i in range(n)])
    out = {"hop_s": HF_HOP / sr, "chroma": np.round(blocks, 3).tolist(), "rms": np.round(rms, 5).tolist()}
    if y_low is not None and n:
        C = np.abs(librosa.cqt(y_low, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=24,
                               bins_per_octave=12))
        low = C[:12] + C[12:]
        m = min(n, low.shape[1] // k)
        lb = np.zeros((12, n))
        lb[:, :m] = low[:, :m * k].reshape(12, m, k).mean(axis=2)
        out["low"] = np.round(lb / (lb.max() or 1.0), 4).tolist()
    return out


def pool_frames(hf: dict, beat_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(12 x n_beats chroma, n_beats energy) from stored harmony frames."""
    C = np.asarray(hf["chroma"], float)
    R = np.asarray(hf["rms"], float)
    n = C.shape[1] if C.ndim == 2 else 0
    idx = np.clip(np.round(np.asarray(beat_times) / hf["hop_s"]).astype(int), 0, n)
    cols, en = [], []
    for a, b in zip(idx[:-1], idx[1:]):
        if a < n:
            cols.append(np.median(C[:, a:max(b, a + 1)], axis=1))
            en.append(float(np.sqrt(np.mean(R[a:max(b, a + 1)] ** 2))))
        else:
            cols.append(np.zeros(12))
            en.append(0.0)
    return (np.array(cols).T if cols else np.zeros((12, 0))), np.array(en)


def pool_low(hf: dict, beat_times: np.ndarray) -> np.ndarray | None:
    """12 x n_beats low-register chroma, each column summing to 1 (0 where silent); None if not stored."""
    if not hf.get("low"):
        return None
    B = np.asarray(hf["low"], float)
    n = B.shape[1]
    idx = np.clip(np.round(np.asarray(beat_times) / hf["hop_s"]).astype(int), 0, n)
    cols = [B[:, a:max(b, a + 1)].mean(axis=1) if a < n else np.zeros(12) for a, b in zip(idx[:-1], idx[1:])]
    P = np.array(cols).T if cols else np.zeros((12, 0))
    tot = P.sum(axis=0, keepdims=True)
    return np.where(tot > 0, P / (tot + 1e-9), 0.0)


DECODE = ("maj", "min", "7")   # the HMM picks roots among these; colours are added per segment after
LOW_W = 0.35                   # weight of the low-register (bass) chroma in a chord's evidence


def recognize_chords(chroma: np.ndarray, energy: np.ndarray, beats_per_bar: int,
                     bass_pc: np.ndarray | None = None, beat_len: float = 1.0,
                     scale: set[int] | None = None, low: np.ndarray | None = None) -> list[dict]:
    """Viterbi decode of a chord HMM over beats. Returns segments {start, end, root, quality}.
    beat_len: beat length in quarter notes (1.5 in compound meters): evidence counts per unit of time.
    scale: if given, only chords built from these pitch classes (the key's own chords) are considered.
    low: 12 x n_beats low-register chroma (columns sum to 1): a chord whose root is the bass note gains.

    Roots are decided among plain triads and dominant 7ths: offering maj7 / m7 / dim / sus4 to the
    decoder lets e.g. Fmaj7 (F A C E) take Am's bars and Dm7 take F's. Those colours are then added to
    a decided segment only where its own chroma clearly has the extra note (refine_quality)."""
    labels = [(r, q) for q in DECODE for r in range(12)]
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
        if low is not None and low.shape[1] == T:
            off = [(r + k) % 12 for k in range(12) if k not in iv]
            em[i] += LOW_W * (low[r] - 0.5 * low[off].mean(axis=0))
        if scale is not None and any((r + k) % 12 not in scale for k in iv):
            em[i] -= 2.0
    quiet = energy < 0.08 * np.percentile(energy, 95)
    em[-1] = np.where(quiet, 1.0, 0.3)       # "no chord"
    logp_em = 18.0 * beat_len ** 0.35 * em   # longer beats carry a bit more evidence (1.5 -> x1.15)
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
        q = refine_quality(r, q, chroma[:, sg["start"]:sg["end"]], scale)
        out.append({"start": sg["start"], "end": sg["end"], "root": r, "quality": q})
    return out


def refine_quality(root: int, quality: str, chroma: np.ndarray, scale: set[int] | None = None) -> str:
    """Add a colour to a decided chord where the segment's chroma clearly carries it: a major or minor
    7th, a diminished fifth, a suspended 4th. Notes outside a locked key's scale are not added."""
    if chroma.size == 0:
        return quality
    m = np.median(chroma, axis=1)
    m = m / (m.max() or 1.0)
    at = lambda k: m[(root + k) % 12]
    ok = lambda k: scale is None or (root + k) % 12 in scale
    if quality == "maj":
        if at(11) >= 0.6 and at(11) > at(10) + 0.15 and ok(11):
            return "maj7"
        if at(5) >= 0.7 and at(4) < 0.35 and ok(5):
            return "sus4"
    elif quality == "min":
        if at(6) >= 0.6 and at(7) < 0.3 and ok(6):
            return "dim"
        if at(10) >= 0.6 and ok(10):
            return "min7"
    return quality
