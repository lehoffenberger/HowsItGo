"""Command line:

  python cli.py transcribe song.mp3 -o out/song          # full pipeline
  python cli.py transcribe song.mp3 --engine classic     # pure DSP (no ML models)
  python cli.py rebuild out/song                         # re-arrange levels from analysis.json
"""
import argparse
import json
import os
import sys

from audio2score import LEVELS, pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Audio -> sheet music at five difficulty levels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("audio")
    t.add_argument("-o", "--out", help="output folder (default: out/<name>)")
    t.add_argument("--engine", choices=["auto", "classic"], default="auto")
    t.add_argument("--title")
    t.add_argument("--meter", type=int, choices=[3, 4], help="force beats per bar instead of detecting it")
    r = sub.add_parser("rebuild")
    r.add_argument("folder")
    args = ap.parse_args()

    if args.cmd == "transcribe":
        name = os.path.splitext(os.path.basename(args.audio))[0]
        out = args.out or os.path.join("out", name)
        score = pipeline.run(args.audio, out, engine=args.engine, title=args.title, meter=args.meter)
    else:
        out = args.folder
        with open(os.path.join(out, "analysis.json")) as f:
            score = pipeline.build_outputs(json.load(f), out)
    print(f"\n{score['title']}: {score['bpm']:.0f} bpm, {score['beats_per_bar']}/4, engines {score['engines']}")
    for lv in LEVELS:
        L = score["levels"][lv]
        counts = ", ".join(f"{p['id']}={len(p['events'])}" for p in L["parts"])
        print(f"  {lv:9s} {L['n_bars']} bars  {counts}  polyrhythms={len(L['polyrhythms'])}")
    print(f"MusicXML + score.json written to {out}")


if __name__ == "__main__":
    sys.exit(main())
