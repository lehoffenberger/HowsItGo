"""Synthesize short songs in different meters, with known notes, for meter / downbeat tests.

  python tests/make_meter_songs.py tests/data

Writes <name>.wav and <name>.truth.json for:
  six8        6/8 ballad, dotted quarter = 66: kick on 1, snare on 4, hats on every 8th,
              arpeggiated piano, melody in quarter-8th (long-short) patterns; starts with a pickup
  six8_soft   the same song without drums (piano, bass and melody only)
  three4      3/4 waltz at 132: bass on 1, chord on 2 and 3 ("oom-pah-pah")
  twelve8     12/8 shuffle, dotted quarter = 54: kick on 1 and 3, snare on 2 and 4, hats on every 8th

Truth times are in quarter notes from the first downbeat (bar 1), like the 4/4 test song.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

SR = 22050
LEAD_IN = 0.6


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(m, dur, amps, decay=2.0, vib=0.0, attack=0.01):
    n = max(1, int(dur * SR))
    t = np.arange(n) / SR
    f = hz(m) * (1 + vib * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(amps))
    env = np.minimum(1, t / attack) * np.exp(-decay * t)
    rel = np.minimum(1, (n - np.arange(n)) / (0.03 * SR))
    return y * env * rel


def add(buf, start_s, sig, gain=1.0):
    i = int(start_s * SR)
    if i < 0:
        sig, i = sig[-i:], 0
    j = min(len(buf), i + len(sig))
    if j > i:
        buf[i:j] += gain * sig[: j - i]


rng = np.random.default_rng(7)


def kick():
    n = int(0.25 * SR); t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12)


def snare():
    n = int(0.2 * SR); t = np.arange(n) / SR
    noise = np.diff(rng.normal(0, 1, n), prepend=0)
    return 0.6 * noise * np.exp(-t * 22) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)


def hat():
    n = int(0.06 * SR); t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    for _ in range(3):
        x = np.diff(x, prepend=0)
    return x / 6 * np.exp(-t * 70)


TRIADS = {"C": (48, [60, 64, 67]), "Am": (45, [57, 60, 64]), "F": (41, [57, 60, 65]), "G": (43, [55, 59, 62]),
          "Dm": (38, [57, 62, 65]), "E7": (40, [56, 59, 62])}
PIANO = [1, .5, .3, .2, .1]
LEAD = [1, .7, .45, .3, .2, .1]


def song(name, ts, q_bpm, prog, melody, drums, piano, bass, bars=16, pickup=()):
    """ts = (num, den); q_bpm = quarter notes per minute; melody/drums/piano/bass in 8th notes per bar
    (repeated every len(prog) bars for chords, melody pattern repeats every len(melody) bars)."""
    num, den = ts
    eighths = num * (8 // den)          # 8th notes per bar
    s8 = 30.0 / q_bpm                   # seconds per 8th
    t_of = lambda e: LEAD_IN + e * s8   # noqa: E731  (e = 8th notes from bar 1)
    total = t_of(bars * eighths) + 1.0
    y = np.zeros(int(total * SR))
    truth = {"time_sig": f"{num}/{den}", "bpm_quarter": q_bpm, "lead_in": LEAD_IN, "melody": [], "bass": [],
             "drums": [], "chords": [], "bar_q": eighths / 2}
    for bar in range(bars):
        e0 = bar * eighths
        ch = prog[bar % len(prog)]
        root, tri = TRIADS[ch]
        truth["chords"].append([e0 / 2, (e0 + eighths) / 2, ch])
        for e, k, d in piano:           # (8th, chord-tone index or -1 for all, length in 8ths)
            for m in (tri if k < 0 else [tri[k % 3] + 12 * (k // 3)]):
                add(y, t_of(e0 + e), tone(m, d * s8 * 0.95, PIANO, decay=1.6), 0.09)
        for e, iv, d in bass:
            m = root + iv
            add(y, t_of(e0 + e), tone(m, d * s8 * 0.9, [1, .6, .3, .15], decay=1.0), 0.3)
            truth["bass"].append([(e0 + e) / 2, (e0 + e + d) / 2, m])
        for e, kind in drums:
            add(y, t_of(e0 + e) + rng.normal(0, 0.004), {"kick": kick, "snare": snare, "hat": hat}[kind](),
                {"kick": 0.8, "snare": 0.45, "hat": 0.22}[kind])
            truth["drums"].append([(e0 + e) / 2, kind])
    # pickup notes end exactly on the first downbeat
    mel = [(-sum(d for _, d, _ in pickup[i:]), d, m) for i, (_, d, m) in enumerate(pickup)]
    for bar in range(bars):
        for e, d, m in melody[bar % len(melody)]:
            mel.append((bar * eighths + e, d, m))
    for e, d, m in mel:
        add(y, t_of(e) + rng.normal(0, 0.008), tone(m, d * s8 * 0.92, LEAD, decay=0.6, vib=0.004, attack=0.02), 0.26)
        truth["melody"].append([e / 2, (e + d) / 2, m])
    y = y / np.max(np.abs(y)) * 0.9
    return name, y, truth


def all_songs():
    # ---- 6/8, dotted quarter = 66 (quarter = 99)
    q66 = 66 * 1.5
    arp = [(0, 0, 1), (1, 1, 1), (2, 2, 1), (3, 3, 1), (4, 2, 1), (5, 1, 1)]   # rolling 8ths
    b68 = [(0, 0, 3), (3, 7, 3)]
    d68 = [(0, "kick"), (3, "snare")] + [(e, "hat") for e in range(6)]
    m68 = [[(0, 4, 76), (4, 2, 74)], [(0, 2, 72), (2, 1, 74), (3, 3, 76)],
           [(0, 3, 77), (3, 2, 76), (5, 1, 74)], [(0, 6, 74)],
           [(0, 2, 72), (2, 1, 71), (3, 2, 72), (5, 1, 74)], [(0, 3, 76), (3, 3, 72)],
           [(0, 2, 77), (2, 1, 76), (3, 2, 74), (5, 1, 72)], [(0, 6, 71)]]
    prog68 = ["C", "Am", "F", "G"]
    pick = [(0, 1, 67)]
    six8 = song("six8", (6, 8), q66, prog68, m68, d68, arp, b68, pickup=pick)
    six8_soft = song("six8_soft", (6, 8), q66, prog68, m68, [], arp, b68, pickup=pick)
    # ---- 3/4 waltz at 132
    wp = [(2, -1, 2), (4, -1, 2)]
    wb = [(0, 0, 2)]
    wd = [(0, "kick"), (2, "hat"), (4, "hat")]
    wm = [[(0, 4, 72), (4, 2, 76)], [(0, 2, 79), (2, 2, 79), (4, 1, 77), (5, 1, 76)],
          [(0, 4, 74), (4, 2, 77)], [(0, 6, 76)]]
    three4 = song("three4", (3, 4), 132, ["C", "F", "G", "C"], wm, wd, wp, wb)
    # ---- 12/8 shuffle, dotted quarter = 54
    q54 = 54 * 1.5
    sp = [(0, -1, 3), (3, -1, 3), (6, -1, 3), (9, -1, 3)]
    sb = [(0, 0, 2), (2, 7, 1), (3, 12, 2), (5, 7, 1), (6, 0, 2), (8, 7, 1), (9, 12, 2), (11, 10, 1)]
    sd = [(0, "kick"), (6, "kick"), (3, "snare"), (9, "snare")] + [(e, "hat") for e in range(12)]
    sm = [[(0, 2, 72), (2, 1, 75), (3, 3, 76), (6, 2, 79), (8, 1, 76), (9, 3, 72)],
          [(0, 6, 77), (6, 2, 76), (8, 1, 74), (9, 3, 72)]]
    twelve8 = song("twelve8", (12, 8), q54, ["C", "F", "C", "G"], sm, sd, sp, sb, bars=12)
    return [six8, six8_soft, three4, twelve8]


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, y, truth in all_songs():
        sf.write(os.path.join(out_dir, name + ".wav"), y.astype(np.float32), SR)
        with open(os.path.join(out_dir, name + ".truth.json"), "w") as f:
            json.dump(truth, f)
        print("wrote", name, f"{len(y) / SR:.1f}s", truth["time_sig"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data")
