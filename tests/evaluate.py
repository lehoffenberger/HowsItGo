"""Score a transcription folder against the synthetic ground truth.

  python tests/evaluate.py out/test_song tests/data/test_song.truth.json

Times are compared in quarter notes from bar 1 (a compound beat is 1.5 quarters).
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


def main(folder, truth_path, level="master"):
    score = json.load(open(f"{folder}/score.json"))
    truth = json.load(open(truth_path))
    L = score["levels"][level]
    u = score.get("beat_unit", 1.0)
    for p in L["parts"]:                       # beats -> quarter notes
        for e in p["events"]:
            e["t"] *= u
            e["d"] *= u
    parts = {p["id"]: p for p in L["parts"]}
    ts_true = truth.get("time_sig", f"{truth.get('beats_per_bar', 4)}/4")
    q_true = truth.get("bpm_quarter", truth.get("bpm"))
    ts = score.get("time_sig", f"{score['beats_per_bar']}/4")
    print(f"meter {ts} (true {ts_true}), tempo {score['bpm'] * u:.1f} quarters/min (true {q_true:.1f}), "
          f"key {score['key']}, engines {score['engines']}")
    res = {"meter": ts == ts_true}
    # a pickup before bar 1 may be written as a (mostly empty) bar of its own: align whole bars first
    bar_q = truth.get("bar_q", truth.get("beats_per_bar", 4))
    ref = [t[0] for t in truth.get("melody") or truth.get("drums")]
    pred_all = [e["t"] for p in L["parts"] for e in p["events"]]

    def hits(off):
        return sum(1 for t in ref if any(abs(x - (t + off)) < 0.07 for x in pred_all))
    off = max((k * bar_q for k in (-1, 0, 1, 2)), key=hits)
    if off:
        print(f"(score starts {off / bar_q:+.0f} bar(s) before the true bar 1: a pickup bar; aligned)")
        for p in L["parts"]:
            for e in p["events"]:
                e["t"] -= off
        for c in score["levels"]["easy"]["chords"]:
            c["start"] -= off / u
            c["end"] -= off / u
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
        x = c["start"] * u
        while x < c["end"] * u - 1e-6:
            names[round(x * 2)] = c["name"]
            x += 0.5
    tot = ok = 0
    for s, e, n in truth["chords"]:
        x = s
        while x < e - 1e-6:
            tot += 1
            ok += names.get(round(x * 2)) == n
            x += 0.5
    res["chords"] = ok / tot
    print(f"chords per-beat accuracy {ok / tot:.2f}")
    poly = L["polyrhythms"]
    print("polyrhythms:", [(p["bar_start"], p["bar_end"], p["label"]) for p in poly])
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
