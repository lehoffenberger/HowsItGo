"""Score a transcription folder against the synthetic ground truth.

  python tests/evaluate.py out/test_song tests/data/test_song.truth.json
"""
import json
import sys


def f1(pred, truth, match):
    used = set()
    tp = 0
    for t in truth:
        for i, p in enumerate(pred):
            if i not in used and match(p, t):
                used.add(i)
                tp += 1
                break
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(truth) if truth else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), prec, rec


def main(folder, truth_path, level="hard"):
    score = json.load(open(f"{folder}/score.json"))
    truth = json.load(open(truth_path))
    L = score["levels"][level]
    parts = {p["id"]: p for p in L["parts"]}
    print(f"tempo {score['bpm']:.1f} (true {truth['bpm']}), meter {score['beats_per_bar']}/4, "
          f"key {score['key']}, engines {score['engines']}")
    res = {}
    for pid in ("melody", "bass"):
        if pid not in parts:
            print(f"{pid}: MISSING")
            continue
        pred = [(e["t"], e["p"][0]) for e in parts[pid]["events"]]
        tr = [(t[0], t[2]) for t in truth[pid]]
        on = f1(pred, tr, lambda p, t: abs(p[0] - t[0]) < 0.07)
        full = f1(pred, tr, lambda p, t: abs(p[0] - t[0]) < 0.07 and p[1] == t[1])
        octv = f1(pred, tr, lambda p, t: abs(p[0] - t[0]) < 0.07 and p[1] % 12 == t[1] % 12)
        res[pid] = full[0]
        print(f"{pid:7s} onset F1 {on[0]:.2f} | onset+pitch F1 {full[0]:.2f} (P {full[1]:.2f} R {full[2]:.2f}) "
              f"| pitch-class F1 {octv[0]:.2f}   n_pred={len(pred)} n_true={len(tr)}")
    if "melody" in parts:
        # does the simplified tune still sound like the tune? Fraction of written melody time where the
        # arrangement sounds the same pitch class (sampled every 16th), and of onsets kept within an 8th.
        ev = parts["melody"]["events"]
        def sounding(b):
            for e in ev:
                if e["t"] <= b < e["t"] + e["d"]:
                    return e["p"][0]
        samples = [(t[0] + k / 4, t[2]) for t in truth["melody"] for k in range(int(round((t[1] - t[0]) * 4)) or 1)]
        same = sum(1 for b, m in samples if (sounding(b) is not None and sounding(b) % 12 == m % 12)) / len(samples)
        kept = sum(1 for t in truth["melody"] if any(abs(e["t"] - t[0]) <= 0.26 for e in ev)) / len(truth["melody"])
        res["tune_pitch"] = same
        res["tune_onsets"] = kept
        print(f"tune fidelity: same pitch {same:.2f} of the time, onsets kept {kept:.2f}")
    if "drums" in parts:
        hits = [(e["t"], k) for e in parts["drums"]["events"] for k in e["k"]]
        for d in ("kick", "snare", "hat"):
            pr = [h for h in hits if h[1] == d]
            tr = [(t[0], t[1]) for t in truth["drums"] if t[1] == d]
            r = f1(pr, tr, lambda p, t: abs(p[0] - t[0]) < 0.07)
            res[d] = r[0]
            print(f"drums {d:5s} F1 {r[0]:.2f} (P {r[1]:.2f} R {r[2]:.2f}) n_pred={len(pr)} n_true={len(tr)}")
    # chords: per-beat accuracy on simplified names
    names = {}
    for c in score["levels"]["easy"]["chords"]:
        for b in range(c["start"], c["end"]):
            names[b] = c["name"]
    tot = ok = 0
    for s, e, n in truth["chords"]:
        for b in range(s, e):
            tot += 1
            ok += names.get(b) == n
    res["chords"] = ok / tot
    print(f"chords per-beat accuracy {ok / tot:.2f}")
    poly = L["polyrhythms"]
    print("polyrhythms:", [(p["bar_start"], p["bar_end"], p["label"]) for p in poly])
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
