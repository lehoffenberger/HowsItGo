"""Sung-melody check for the note segmenter.

Synthesizes a voice-like line with the things real singing has and sheet music doesn't: vibrato,
scoops into notes, slides between legato notes, pitch drift, consonant gaps and repeated syllables on
one pitch. Then tracks f0 and segments it, and scores the notes against the written melody.

  python tests/vocal_check.py            # prints F1 and note counts
  python tests/vocal_check.py out.wav    # also writes the audio
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from audio2score import harmony, pitch  # noqa: E402

SR = 22050
BPM = 84.0
SPB = 60 / BPM
LEAD = 0.4
# (beat, length, midi, new_syllable)   D major; includes a 16th-note melisma and repeated notes
MELODY = [
    (0, 1, 62, 1), (1, 1, 66, 1), (2, 1.5, 69, 1), (3.5, .5, 71, 1), (4, 2, 69, 1), (6, 1, 66, 1), (7, 1, 64, 1),
    (8, 1, 62, 1), (9, 1, 62, 1), (10, .5, 64, 1), (10.5, .5, 66, 1), (11, 1, 67, 1), (12, 4, 66, 1),
    (16, 1, 69, 1), (17, .5, 71, 1), (17.5, .25, 73, 0), (17.75, .25, 71, 0), (18, 2, 69, 1), (20, 1, 74, 1),
    (21, 1, 73, 1), (22, 1, 71, 1), (23, 1, 69, 1), (24, 1.5, 67, 1), (25.5, .5, 66, 1), (26, 1, 64, 1),
    (27, 1, 64, 1), (28, 4, 62, 1),
]


def synth(seed=3):
    rng = np.random.default_rng(seed)
    total = LEAD + 33 * SPB
    n = int(total * SR)
    f = np.full(n, np.nan)
    amp = np.zeros(n)
    noise = np.zeros(n)
    for i, (b, d, m, syl) in enumerate(MELODY):
        s, e = int((LEAD + b * SPB) * SR), int((LEAD + (b + d) * SPB) * SR)
        t = np.arange(e - s) / SR
        detune = rng.normal(0, 0.12) + np.cumsum(rng.normal(0, 0.0006, e - s))          # drift
        scoop = (-rng.uniform(1.0, 2.0) * np.exp(-t / 0.045)) if syl and rng.random() < 0.6 else 0
        depth = 0.55 * np.clip((t - 0.22) / 0.25, 0, 1)                                     # vibrato fades in
        vib = depth * np.sin(2 * np.pi * rng.uniform(5.0, 6.2) * t + rng.uniform(0, 6))
        f[s:e] = m + detune + scoop + vib
        a = np.ones(e - s)
        if syl and i > 0:                                  # consonant: short dip + noise burst
            k = int(0.05 * SR)
            a[:k] = np.linspace(0.05, 1, k) ** 2
            noise[s:s + k] += rng.normal(0, 0.15, k) * np.hanning(k)
        nxt = MELODY[i + 1] if i + 1 < len(MELODY) else None
        if nxt and nxt[0] == b + d and not nxt[3]:         # legato slide into the next note
            k = int(0.06 * SR)
            f[e - k:e] += np.linspace(0, nxt[2] - m, k) * np.linspace(0, 1, k) ** 2
        amp[s:e] = a * (0.8 + 0.2 * rng.random())
    hz = 440 * 2 ** ((np.nan_to_num(f, nan=60) - 69) / 12)
    phase = 2 * np.pi * np.cumsum(hz) / SR
    y = np.zeros(n)
    for k in range(1, 24):                                 # vowel "ah" formants on a glottal-ish source
        fk = k * hz
        g = sum(A / (1 + ((fk - F) / B) ** 2) for F, B, A in ((750, 90, 1.0), (1200, 110, 0.6), (2600, 160, 0.25)))
        y += (g / k) * np.sin(k * phase) * (fk < SR / 2)
    env = np.convolve(amp, np.ones(220) / 220, mode="same")
    y = y * env + noise + rng.normal(0, 0.003, n)
    return (y / np.max(np.abs(y)) * 0.8).astype(np.float32)


def truth():
    return [(LEAD + b * SPB, m) for b, d, m, _ in MELODY]


def score(notes, tol=0.09):
    tr = truth()
    used, tp = set(), 0
    for t, m in tr:
        for i, n in enumerate(notes):
            if i not in used and abs(n.onset - t) < tol and n.midi == m:
                used.add(i); tp += 1
                break
    p, r = tp / max(1, len(notes)), tp / len(tr)
    return {"F1": round(2 * p * r / (p + r), 3) if p + r else 0, "P": round(p, 2), "R": round(r, 2),
            "n_pred": len(notes), "n_true": len(tr)}


def main(out=None):
    y = synth()
    if out:
        import soundfile as sf
        sf.write(out, y, SR)
    times, f0, conf, energy = pitch.track_f0(y, SR, 75, 1100, "auto")
    scale = harmony.scale_pcs(2, "major")
    res = score(pitch.segment_notes(times, f0, energy, y, SR, spb=SPB, scale=scale))
    print("segmenter:", res)
    return res, (times, f0, energy, y)


if __name__ == "__main__":
    main(*sys.argv[1:])
