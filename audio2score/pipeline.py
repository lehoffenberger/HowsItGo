"""Run everything: audio -> analysis.json -> score.json + one MusicXML file per level."""
from __future__ import annotations

import json
import os

from . import LEVELS, analysis as analysis_mod, levels, notation


def build_outputs(analysis: dict, out_dir: str, progress=None) -> dict:
    """(Re)build all levels from an analysis. Cheap: no ML involved."""
    os.makedirs(out_dir, exist_ok=True)
    score = {"title": analysis["title"], "duration": analysis["duration"], "bpm": analysis["grid"]["bpm"],
             "beats_per_bar": analysis["grid"]["beats_per_bar"], "key": analysis["key"],
             "engines": analysis["engines"], "levels": {}}
    for i, lv_name in enumerate(LEVELS):
        if progress:
            progress("notation", 0.93 + 0.06 * i / len(LEVELS), f"writing {lv_name} score")
        lv = levels.build_level(analysis, lv_name)
        notation.to_musicxml(lv, analysis, os.path.join(out_dir, f"{lv_name}.musicxml"))
        score["levels"][lv_name] = levels.level_to_json(lv)
    with open(os.path.join(out_dir, "score.json"), "w") as f:
        json.dump(score, f)
    return score


def run(audio_path: str, out_dir: str, engine: str = "auto", title: str | None = None, progress=None,
        meter: int | None = None) -> dict:
    kw = {"progress": progress} if progress else {}
    a = analysis_mod.analyze(audio_path, out_dir, engine=engine, title=title, meter=meter, **kw)
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(a, f)
    return build_outputs(a, out_dir, progress)
