"""Synthesize a short song with known notes, so the pipeline can be scored against ground truth.

16 bars of 4/4 at 100 bpm in G major: G-Em-C-D. Melody with 8ths and quarters; bars 9-10 the
melody plays 8th-note triplets while the hi-hat keeps straight 8ths (a 3:2 polyrhythm).
Writes <out>.wav and <out>.truth.json.
"""
import json
import sys

import numpy as np
import soundfile as sf

SR = 22050
BPM = 100.0
SPB = 60.0 / BPM
LEAD_IN = 0.5  # seconds of silence before bar 1


def t_of(beat):
    return LEAD_IN + beat * SPB


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(m, dur, amps, decay=2.0, vib=0.0, attack=0.01):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(m) * (1 + vib * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(amps))
    env = np.minimum(1, t / attack) * np.exp(-decay * t)
    rel = np.minimum(1, (n - np.arange(n)) / (0.03 * SR))
    return y * env * rel


def add(buf, start_s, sig, gain=1.0):
    i = int(start_s * SR)
    j = min(len(buf), i + len(sig))
    buf[i:j] += gain * sig[: j - i]


def main(out):
    bars = 16
    total = t_of(bars * 4) + 1.0
    y = np.zeros(int(total * SR))
    rng = np.random.default_rng(1)
    truth = {"bpm": BPM, "beats_per_bar": 4, "lead_in": LEAD_IN, "melody": [], "bass": [], "drums": [],
             "chords": [], "key": "G major", "polyrhythm_bars": [9, 10]}

    prog = [(43, "maj", "G"), (40, "min", "Em"), (36, "maj", "C"), (38, "maj", "D")]
    triads = {"G": [55, 59, 62], "Em": [52, 55, 59], "C": [52, 55, 60], "D": [54, 57, 62]}
    for bar in range(bars):
        root, q, name = prog[bar % 4]
        b0 = bar * 4
        truth["chords"].append([b0, b0 + 4, name])
        # piano-ish chords: half notes
        for hb in (0, 2):
            for m in triads[name]:
                add(y, t_of(b0 + hb), tone(m, 2 * SPB * 0.95, [1, .5, .3, .2, .1], decay=1.5), 0.10)
        # bass: root on 1, root on 2.5, fifth on 3, root on 4
        for bb, iv, dur in ((0, 0, 1.5), (1.5, 0, 0.5), (2, 7, 1.0), (3, 12, 1.0)):
            m = root + iv
            add(y, t_of(b0 + bb), tone(m, dur * SPB * 0.9, [1, .6, .3, .15], decay=1.0), 0.32)
            truth["bass"].append([b0 + bb, b0 + bb + dur, m])

    # melody (beats, dur, midi) per 4-bar phrase, triplets in bars 9-10 (0-based 8-9)
    phrase = [(0, 1, 71), (1, .5, 72), (1.5, .5, 74), (2, 2, 74),
              (4, 1, 71), (5, 1, 67), (6, 1, 71), (7, 1, 72),
              (8, .5, 72), (8.5, .5, 71), (9, 1, 69), (10, 2, 67),
              (12, 1, 66), (13, 1, 69), (14, 2, 74)]
    trip = [(0, 71), (1/3, 72), (2/3, 74), (1, 76), (4/3, 74), (5/3, 72), (2, 71), (7/3, 69), (8/3, 67), (3, 69)]
    mel = []
    for rep in range(4):
        for b, d, m in phrase:
            beat = rep * 16 + b
            if 32 <= beat < 40:
                continue
            mel.append((beat, d, m))
    for bar in (8, 9):
        for b, m in trip:
            mel.append((bar * 4 + b, 1 / 3 if b < 3 else 1, m))
    mel.sort()
    for b, d, m in mel:
        jitter = rng.normal(0, 0.008)
        add(y, t_of(b) + jitter, tone(m, d * SPB * 0.92, [1, .7, .45, .3, .2, .1], decay=0.6, vib=0.004, attack=0.02), 0.26)
        truth["melody"].append([b, b + d, m])

    # drums
    def kick():
        n = int(0.25 * SR); t = np.arange(n) / SR
        f = 50 + 90 * np.exp(-t * 35)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12)

    def snare():
        n = int(0.2 * SR); t = np.arange(n) / SR
        noise = rng.normal(0, 1, n)
        noise = np.diff(noise, prepend=0)  # brighten
        return (0.6 * noise * np.exp(-t * 22) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30))

    def hat():
        n = int(0.06 * SR); t = np.arange(n) / SR
        x = rng.normal(0, 1, n)
        for _ in range(3):
            x = np.diff(x, prepend=0)
        return x / 6 * np.exp(-t * 70)

    for bar in range(bars):
        b0 = bar * 4
        for b in (0, 2, 2.5):
            add(y, t_of(b0 + b), kick(), 0.8); truth["drums"].append([b0 + b, "kick"])
        for b in (1, 3):
            add(y, t_of(b0 + b), snare(), 0.45); truth["drums"].append([b0 + b, "snare"])
        for k in range(8):
            add(y, t_of(b0 + k / 2), hat(), 0.25); truth["drums"].append([b0 + k / 2, "hat"])

    y = y / np.max(np.abs(y)) * 0.9
    sf.write(out + ".wav", y.astype(np.float32), SR)
    with open(out + ".truth.json", "w") as f:
        json.dump(truth, f)
    print("wrote", out + ".wav", f"{len(y) / SR:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_song")
