"""Run everything: audio -> analysis.json -> score.json + one MusicXML file per level."""
from __future__ import annotations

import json
import os

from . import LEVELS, analysis as analysis_mod, harmony, levels, lyrics, notation, rhythm


# Bump when score.json gains fields or the levels are built differently: older pieces are then
# rebuilt from their analysis the next time they are opened (see refresh).
SCORE_FORMAT = 5


def _score_head(analysis: dict) -> dict:
    g = analysis["grid"]
    return {"format": SCORE_FORMAT, "title": analysis["title"], "duration": analysis["duration"], "bpm": g["bpm"],
            "beats_per_bar": g["beats_per_bar"], "time_sig": g.get("time_sig", f'{g["beats_per_bar"]}/4'),
            "beat_unit": 1.5 if g.get("compound") else 1.0,
            "time_sig_auto": (analysis.get("grid_auto") or g).get("time_sig", f'{g["beats_per_bar"]}/4'),
            "grid_edited": bool(analysis.get("grid_auto")) and analysis.get("grid_auto") != g,
            "key": analysis["key"], "key_auto": analysis.get("key_auto") or analysis["key"],
            "key_locked": harmony.key_locked(analysis), "key_lock_auto": analysis.get("key_lock_auto"),
            "key_lock_set": analysis.get("key_lock") is not None,
            "accomp": analysis.get("accomp") or "auto",
            "accomp_levels": {lv: levels.accomp_style(analysis, lv) for lv in LEVELS},
            "drums_style": analysis.get("drums_style") or "auto",
            "drums_levels": {lv: levels.drum_style(analysis, lv) for lv in LEVELS},
            "has_drums": bool(analysis["parts"].get("drums")),
            "lyrics": (analysis.get("lyrics") or {}).get("source"),
            "lyrics_possible": lyrics.available() and "vocals" in analysis["engines"].get("melody", ""),
            "transpose": int(analysis.get("transpose") or 0), "key_written": levels.transposed(analysis)["key"],
            "engines": analysis["engines"], "levels": {}}


def build_score(analysis: dict, out_dir: str) -> dict:
    """score.json only (all levels, for the player): fast, no MusicXML."""
    os.makedirs(out_dir, exist_ok=True)
    score = _score_head(analysis)
    written = levels.transposed(analysis)
    for lv_name in LEVELS:
        score["levels"][lv_name] = levels.level_to_json(levels.build_level(written, lv_name))
    with open(os.path.join(out_dir, "score.json"), "w") as f:
        json.dump(score, f)
    return score


def write_musicxml(analysis: dict, out_dir: str, level: str) -> str:
    path = os.path.join(out_dir, f"{level}.musicxml")
    tmp = path + ".tmp"
    written = levels.transposed(analysis)
    notation.to_musicxml(levels.build_level(written, level), written, tmp)
    os.replace(tmp, path)
    return path


def build_outputs(analysis: dict, out_dir: str, progress=None) -> dict:
    """(Re)build all levels from an analysis. Cheap: no ML involved."""
    os.makedirs(out_dir, exist_ok=True)
    score = _score_head(analysis)
    written = levels.transposed(analysis)
    for i, lv_name in enumerate(LEVELS):
        if progress:
            progress("notation", 0.93 + 0.06 * i / len(LEVELS), f"writing {lv_name} score")
        lv = levels.build_level(written, lv_name)
        notation.to_musicxml(lv, written, os.path.join(out_dir, f"{lv_name}.musicxml"))
        score["levels"][lv_name] = levels.level_to_json(lv)
    with open(os.path.join(out_dir, "score.json"), "w") as f:
        json.dump(score, f)
    return score


def run(audio_path: str, out_dir: str, engine: str = "auto", title: str | None = None, progress=None,
        meter: str | int | None = None) -> dict:
    kw = {"progress": progress} if progress else {}
    a = analysis_mod.analyze(audio_path, out_dir, engine=engine, title=title, meter=meter, **kw)
    if lyrics.available() and vocals_path(out_dir) and "vocals" in a["engines"].get("melody", ""):
        if progress:
            progress("lyrics", 0.9, "lyrics (Whisper)")
        try:
            a["lyrics"] = find_lyrics(out_dir)
            a["engines"]["lyrics"] = f"Whisper {lyrics.MODEL} on vocals"
        except Exception as e:  # lyrics are a bonus: the score is still worth having
            print(f"lyrics failed: {e}")
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(a, f)
    return build_outputs(a, out_dir, progress)


def rekey(out_dir: str, musicxml: bool = True, **kw) -> dict:
    """Apply a reader's key correction (see analysis.set_key) to a finished piece and rebuild its scores."""
    return _rewrite(out_dir, lambda a: analysis_mod.set_key(a, **kw), musicxml)


def rearrange(out_dir: str, accomp: str, musicxml: bool = True) -> dict:
    """The reader's choice of piano part: one of levels.ACCOMP_STYLES."""
    def change(a):
        a = dict(a)
        if accomp == "auto":
            a.pop("accomp", None)
        else:
            a["accomp"] = accomp
        return a
    return _rewrite(out_dir, change, musicxml)


def redrum(out_dir: str, style: str, musicxml: bool = True) -> dict:
    """The reader's choice of drum part: one of levels.DRUM_STYLES."""
    def change(a):
        a = dict(a)
        if style == "auto":
            a.pop("drums_style", None)
        else:
            a["drums_style"] = style
        return a
    return _rewrite(out_dir, change, musicxml)


def transpose(out_dir: str, semitones: int, musicxml: bool = True) -> dict:
    """The reader's transposition, in semitones (0 = as recorded)."""
    def change(a):
        a = dict(a)
        if semitones:
            a["transpose"] = int(semitones)
        else:
            a.pop("transpose", None)
        return a
    return _rewrite(out_dir, change, musicxml)


def vocals_path(out_dir: str) -> str | None:
    p = os.path.join(out_dir, "stems", "vocals.flac")
    return p if os.path.exists(p) else None


def find_lyrics(out_dir: str) -> dict:
    import soundfile as sf
    y, sr = sf.read(vocals_path(out_dir), dtype="float32")
    return lyrics.transcribe(y, sr)


def set_lyrics(out_dir: str, action: str, text: str | None = None, musicxml: bool = True) -> dict:
    """action "find": listen for the words (Whisper; a minute or two); "text": the reader's lyrics, lined
    up with the heard words' timing; "heard": back to the words as heard; "remove": no lyrics."""
    def change(a):
        a = dict(a)
        if action == "remove":
            a.pop("lyrics", None)
            a["engines"] = {k: v for k, v in a["engines"].items() if k != "lyrics"}
            return a
        lyr = a.get("lyrics")
        if action == "find" or not lyr:
            lyr = find_lyrics(out_dir)
            a["engines"] = dict(a["engines"], lyrics=f"Whisper {lyrics.MODEL} on vocals")
        if action == "text":
            lyr = lyrics.align_text(lyr, text or "")
        elif action == "heard":
            lyr = {**lyr, "words": lyr.get("heard") or lyr["words"], "source": "heard"}
        a["lyrics"] = lyr
        return a
    return _rewrite(out_dir, change, musicxml)


def refresh(out_dir: str) -> dict:
    """Rebuild a piece made by an older version from its analysis (score.json now, MusicXML on demand)."""
    return _rewrite(out_dir, lambda a: a, musicxml=False)


def _rewrite(out_dir: str, change, musicxml: bool) -> dict:
    path = os.path.join(out_dir, "analysis.json")
    with open(path) as f:
        a = change(json.load(f))
    with open(path, "w") as f:
        json.dump(a, f)
    if musicxml:
        return build_outputs(a, out_dir)
    for lv in LEVELS:
        p = os.path.join(out_dir, f"{lv}.musicxml")
        if os.path.exists(p):
            os.remove(p)
    return build_score(a, out_dir)


def regrid(out_dir: str, time_sig: str | None = None, shift: int = 0, reset: bool = False,
           musicxml: bool = True) -> dict:
    """Apply a reader's meter / bar-line correction to a finished piece and rebuild its scores.
    musicxml=False writes only score.json and removes the (now stale) MusicXML files, for the
    server to rebuild them on demand."""
    def change(a):
        a.setdefault("grid_auto", a["grid"])
        if reset:
            a = analysis_mod.apply_grid(a, rhythm.BeatGrid.from_dict(a["grid_auto"]))
            a["grid"] = a["grid_auto"]
            return a
        return analysis_mod.regrid(a, time_sig, shift)
    return _rewrite(out_dir, change, musicxml)
