"""Polyphonic note transcription.

* ML engine: Spotify's Basic Pitch.
* Classic engine: constant-Q transform + harmonic summation with iterative harmonic subtraction
  (a simplified Klapuri-style multi-pitch estimator). Pure Fourier-domain signal processing.
"""
from __future__ import annotations

import os
import tempfile

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, binary_opening

from .pitch import Note


def basic_pitch_available() -> bool:
    try:
        import basic_pitch  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe_basic_pitch(y: np.ndarray, sr: int, fmin: float | None = None, fmax: float | None = None,
                           onset_threshold: float = 0.5, frame_threshold: float = 0.3,
                           min_note_ms: float = 90.0) -> list[Note]:
    import logging
    logging.getLogger().setLevel(logging.ERROR)
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    import contextlib
    import io
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        p = os.path.join(td, "in.wav")
        sf.write(p, y, sr)
        _, _, events = predict(p, ICASSP_2022_MODEL_PATH, onset_threshold=onset_threshold,
                               frame_threshold=frame_threshold, minimum_note_length=min_note_ms,
                               minimum_frequency=fmin, maximum_frequency=fmax, melodia_trick=True)
    notes = [Note(float(s), float(e), int(p), float(a)) for s, e, p, a, _ in events]
    if notes:
        vmax = max(n.vel for n in notes) or 1.0
        for n in notes:
            n.vel = float(min(1.0, n.vel / vmax))
    notes.sort(key=lambda n: (n.onset, n.midi))
    return notes


def transcribe_classic(y: np.ndarray, sr: int, midi_lo: int = 36, midi_hi: int = 96, max_poly: int = 6,
                       hop: int = 512, rel_threshold: float = 0.28) -> list[Note]:
    bpo = 36                               # 3 bins per semitone
    n_harm = 8
    weights = 0.84 ** np.arange(n_harm)
    fmin = librosa.midi_to_hz(midi_lo)
    top_hz = 0.45 * sr
    n_bins = int(np.floor(bpo * np.log2(top_hz / fmin)))
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins, bins_per_octave=bpo))
    X = np.log1p(50.0 * C / (C.max() + 1e-9))
    # spectral whitening: remove the slowly varying spectral envelope so timbre matters less
    env = librosa.decompose.nn_filter(X, aggregate=np.median, metric="cosine") if X.shape[1] > 30 else 0
    X = np.maximum(X - 0.5 * env, 0)
    pitches = np.arange(midi_lo, midi_hi + 1)
    # bin index of harmonic h of each pitch
    idx = ((pitches - midi_lo)[:, None] * 3 + np.round(bpo * np.log2(np.arange(1, n_harm + 1)))[None, :]).astype(int)
    valid = idx < n_bins - 1
    idx = np.minimum(idx, n_bins - 2)
    T = X.shape[1]
    cols = np.arange(T)
    roll = np.zeros((len(pitches), T))
    first = None
    for it in range(max_poly):
        Xm = np.maximum(np.maximum(X[:-2], X[1:-1]), X[2:])          # tolerate +-1/3 semitone
        Xm = np.vstack([Xm[:1], Xm, Xm[-1:]])
        sal = np.einsum("ph,pht->pt", weights[None, :] * valid, Xm[idx])   # (pitch, time)
        best = np.argmax(sal, axis=0)
        val = sal[best, cols]
        if first is None:
            first = val.copy()
            scale = np.percentile(first, 99) + 1e-9
        keep = (val > rel_threshold * scale) & (val > 0.45 * first)
        if not keep.any():
            break
        roll[best[keep], cols[keep]] = np.maximum(roll[best[keep], cols[keep]], val[keep])
        for h in range(n_harm):  # subtract the explained harmonics
            rows = idx[best, h]
            for d in (-1, 0, 1):
                r = np.clip(rows + d, 0, n_bins - 1)
                X[r[keep], cols[keep]] *= 0.25

    active = roll > 0
    active = binary_closing(active, structure=np.ones((1, 3)))
    active = binary_opening(active, structure=np.ones((1, 4)))
    onset_t = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="frames", delta=0.08)
    is_onset = np.zeros(T, bool)
    is_onset[np.clip(onset_t, 0, T - 1)] = True
    t_of = librosa.frames_to_time(np.arange(T + 1), sr=sr, hop_length=hop)
    vmax = roll.max() or 1.0
    notes: list[Note] = []
    for pi, p in enumerate(pitches):
        row = active[pi]
        t = 0
        while t < T:
            if not row[t]:
                t += 1
                continue
            s = t
            t += 1
            while t < T and row[t] and not (is_onset[t] and roll[pi, t] > 1.3 * roll[pi, t - 1]):
                t += 1
            if t - s >= 4:
                notes.append(Note(float(t_of[s]), float(t_of[t]), int(p),
                                  float(np.sqrt(roll[pi, s:t].mean() / vmax))))
    notes.sort(key=lambda n: (n.onset, n.midi))
    return notes


# --------------------------------------------------------------------------------------
# Splitting a polyphonic note set into lines
# --------------------------------------------------------------------------------------

GHOST_INTERVALS = {12, 19, 24, 28}


def drop_outliers(notes: list[Note], max_jump: int = 12, max_dur: float = 0.45) -> list[Note]:
    """Remove short notes that leap more than an octave away from the surrounding line."""
    if len(notes) < 5:
        return notes
    ps = np.array([n.midi for n in notes])
    keep = []
    for i, n in enumerate(notes):
        ctx = np.r_[ps[max(0, i - 3):i], ps[i + 1:i + 4]]
        if abs(n.midi - np.median(ctx)) > max_jump and n.offset - n.onset < max_dur:
            continue
        keep.append(n)
    return keep


def drop_ghost_harmonics(notes: list[Note], ratio: float = 0.75) -> tuple[list[Note], list[Note]]:
    """Split off notes that look like overtones (octave, 12th, 2 octaves...) of a simultaneous,
    louder lower note. Returns (kept, ghosts)."""
    notes = sorted(notes, key=lambda n: n.onset)
    keep, ghosts = [], []
    for i, n in enumerate(notes):
        ghost = False
        for j in range(max(0, i - 12), min(len(notes), i + 12)):
            m = notes[j]
            if m is n or (n.midi - m.midi) not in GHOST_INTERVALS or abs(m.onset - n.onset) > 0.06:
                continue
            overlap = min(m.offset, n.offset) - max(m.onset, n.onset)
            if overlap > 0.6 * (n.offset - n.onset) and n.vel <= ratio * m.vel:
                ghost = True
                break
        (ghosts if ghost else keep).append(n)
    return keep, ghosts


def drop_high_blips(notes: list, max_dur: float = 0.3, above: int = 79) -> list:
    """Accompaniment notes ([onset s, offset s, midi, vel]) that are short blips an octave or more above
    everything else sounding and above the treble staff (from G5), when they are an overtone of a note
    still ringing (or a 12th and more above the chord). A transcriber hears these in the bright attack or the harmonics of a held chord;
    written out they sit on ledger lines far above the right hand. Drop_ghost_harmonics misses them:
    they start in the middle of the note they come from."""
    out = []
    for n in notes:
        a, b, p = n[0], n[1], n[2]
        if b - a >= max_dur or p < above:
            out.append(n)
            continue
        under = [m[2] for m in notes if m is not n and m[0] <= a + 0.03 and m[1] > a + 0.02 and m[2] < p]
        over = [m for m in notes if m is not n and m[0] <= a + 0.03 and m[1] > a + 0.02 and m[2] >= p]
        if not under or over:
            out.append(n)
            continue
        gap = p - max(under)
        if gap >= 19 or (gap >= 12 and any((p - m) in GHOST_INTERVALS for m in under)):
            continue
        out.append(n)
    return out


def skyline(notes: list[Note], top: bool = True, tol: float = 0.05, min_pitch: int | None = None,
            max_pitch: int | None = None) -> tuple[list[Note], list[Note]]:
    """Extract the top (or bottom) line: at each onset cluster keep the extreme pitch."""
    if not notes:
        return [], []
    if top:  # an overtone of the melody must not become the melody
        notes, ghosts = drop_ghost_harmonics(notes, ratio=1.3)
    else:
        ghosts = []
    notes = sorted(notes, key=lambda n: n.onset)
    line: list[Note] = []
    rest: list[Note] = []
    i = 0
    while i < len(notes):
        j = i
        while j < len(notes) and notes[j].onset - notes[i].onset < tol:
            j += 1
        group = notes[i:j]
        cand = [n for n in group if (min_pitch is None or n.midi >= min_pitch) and
                (max_pitch is None or n.midi <= max_pitch)]
        pick = (max if top else min)(cand, key=lambda n: n.midi) if cand else None
        if pick is not None and line and line[-1].offset > pick.onset:
            prev = line[-1]
            # don't let an inner voice interrupt a sustained outer note
            if (top and pick.midi < prev.midi) or (not top and pick.midi > prev.midi):
                if prev.offset - pick.onset > 0.5 * (pick.offset - pick.onset):
                    pick = None
            if pick is not None:
                prev.offset = max(prev.onset + 0.03, pick.onset)
        for n in group:
            (line if n is pick else rest).append(n)
        i = j
    if ghosts:  # ghosts of the extracted line are dropped; others stay in the accompaniment
        lp = [(n.onset, n.midi) for n in line]
        rest += [g for g in ghosts if not any(abs(g.onset - o) < 0.06 and (g.midi - p) in GHOST_INTERVALS
                                              for o, p in lp)]
        rest.sort(key=lambda n: n.onset)
    return line, rest
