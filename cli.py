"""Command line:

  python cli.py transcribe song.mp3 -o out/song          # full pipeline
  python cli.py transcribe song.mp3 --engine classic     # pure DSP (no ML models)
  python cli.py transcribe "https://www.youtube.com/watch?v=..."   # links (yt-dlp)
  python cli.py transcribe "Voice Memo.m4a"               # anything ffmpeg can read
  python cli.py rebuild out/song                         # re-arrange levels from analysis.json
"""
import argparse
import json
import os
import sys

import shutil

from audio2score import LEVELS, audio_io, pipeline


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
        src, title = args.audio, args.title
        name = os.path.splitext(os.path.basename(src))[0]
        if src.startswith(("http://", "https://")):
            out = args.out or os.path.join("out", "link")
            src, page_title = audio_io.fetch_url(src, out)
            title = title or page_title
        else:
            out = args.out or os.path.join("out", name)
            os.makedirs(out, exist_ok=True)
            if os.path.splitext(src)[1].lower() not in audio_io.NATIVE_EXTS:
                src = shutil.copy(src, os.path.join(out, "source" + os.path.splitext(src)[1].lower()))
        src = audio_io.normalize_audio(src)
        score = pipeline.run(src, out, engine=args.engine, title=title or name, meter=args.meter)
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
