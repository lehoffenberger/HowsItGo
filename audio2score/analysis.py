"""Stage 1: audio -> raw transcription (notes in seconds, beat grid, key, chords).

The result is saved as analysis.json; every difficulty level is derived from it (levels.py), so
re-arranging never needs the heavy models again.
"""
from __future__ import annotations

import os
import time
from typing import Callable

import numpy as np
import soundfile as sf

from . import audio_io, drums, harmony, pitch, polyphonic, rhythm, singing
from .pitch import Note

Progress = Callable[[str, float, str], None]


def _noop(stage: str, frac: float, msg: str) -> None:
    print(f"[{frac * 100:5.1f}%] {stage}: {msg}", flush=True)


def _drop_duplicates(acc: list[Note], line: list[Note]) -> list[Note]:
    """Remove accompaniment notes that duplicate notes of another line (same pitch, overlapping)."""
    out = []
    for n in acc:
        dup = False
        for m in line:
            if m.midi == n.midi and min(m.offset, n.offset) - max(m.onset, n.onset) > 0.5 * (n.offset - n.onset):
                dup = True
                break
        if not dup:
            out.append(n)
    return out


def analyze(path: str, out_dir: str, engine: str = "auto", title: str | None = None,
            max_seconds: float = 12 * 60, meter: str | int | None = None, progress: Progress = _noop) -> dict:
    """engine: 'auto' (use ML models when installed) or 'classic' (pure DSP: HPSS, pYIN, CQT, NMF)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    log = lambda m: progress("analyze", -1, m)  # noqa: E731
    sr = audio_io.SR
    progress("load", 0.02, "decoding audio")
    y = audio_io.load_mono(path, sr, max_seconds)
    duration = len(y) / sr
    use_ml = engine == "auto"
    engines = {}

    # ---- 1. source separation
    stems = None
    sdir = os.path.join(out_dir, "stems")
    names = ("drums", "bass", "other", "vocals")
    if use_ml and all(os.path.exists(os.path.join(sdir, f"{k}.flac")) for k in names):
        progress("separate", 0.05, "re-using separated stems")
        stems = {k: sf.read(os.path.join(sdir, f"{k}.flac"), dtype="float32")[0] for k in names}
        engines["separation"] = "demucs-htdemucs"
    elif use_ml and audio_io.demucs_available():
        progress("separate", 0.05, "separating drums / bass / vocals / other (Demucs)")
        try:
            stems = audio_io.separate_demucs(path, sr, max_seconds, log)
            engines["separation"] = "demucs-htdemucs"
        except Exception as e:  # pragma: no cover
            log(f"Demucs failed ({e}); using HPSS")
    if stems is None:
        progress("separate", 0.05, "harmonic/percussive separation (HPSS)")
        stems = audio_io.separate_hpss(y)
        engines["separation"] = "hpss"
    separated = engines["separation"] != "hpss"
    n = len(y)
    for k in stems:
        stems[k] = np.pad(stems[k], (0, max(0, n - len(stems[k]))))[:n]
    if separated:
        os.makedirs(sdir, exist_ok=True)
        for k, v in stems.items():
            sf.write(os.path.join(sdir, f"{k}.flac"), v, sr)

    mix_rms = audio_io.rms(y) or 1e-9
    level = {k: audio_io.rms(v) / mix_rms for k, v in stems.items()}
    log("stem levels " + ", ".join(f"{k}={v:.2f}" for k, v in level.items()))

    # ---- 2. polyphonic notes (accompaniment, and melody/bass when they can't be isolated)
    harm_src = stems["other"] if separated else stems["other"]
    progress("harmony", 0.35, "polyphonic note detection" + (" (Basic Pitch)" if use_ml else " (CQT harmonic summation)"))
    if use_ml and polyphonic.basic_pitch_available():
        acc = polyphonic.transcribe_basic_pitch(harm_src, sr, fmin=librosa_midi_hz(28), fmax=librosa_midi_hz(100))
        engines["accompaniment"] = "basic-pitch"
    else:
        acc = polyphonic.transcribe_classic(harm_src, sr)
        engines["accompaniment"] = "cqt-harmonic-summation"
    if level["other"] < 0.05 and separated:
        acc = []

    # ---- 3. melody
    progress("melody", 0.5, "melody pitch tracking")
    melody: list[Note] = []
    f0_eng = "auto" if use_ml else "pyin"
    curves: dict[str, tuple] = {}   # f0 curves, re-segmented once tempo and key are known
    vocal_present = separated and level["vocals"] > 0.12
    sung = None   # notes from the singing model, pitches as floats: put in tune once the key is known
    if vocal_present and use_ml and singing.available():
        progress("melody", 0.5, "sung notes (GAME singing transcription)")
        try:
            sung = singing.transcribe(stems["vocals"], sr, log) or None
        except Exception as e:  # no network for the first download, a broken model file...
            log(f"singing transcription failed ({e}); using pitch tracking")
        if sung:
            melody = [Note(a, b, int(round(m)), v) for a, b, m, v in sung]
            engines["melody"] = "GAME singing transcription on vocals"
    if vocal_present and not melody:
        curves["melody"] = (pitch.track_f0(stems["vocals"], sr, 75.0, 1100.0, f0_eng), stems["vocals"])
        melody = pitch.segment_notes(*curves["melody"][0][:2], curves["melody"][0][3], stems["vocals"], sr)
        engines["melody"] = ("crepe" if use_ml and pitch.crepe_available() else "pyin") + " on vocals"
        if not melody:
            curves.pop("melody")
    if not melody:
        if acc:
            melody, acc = polyphonic.skyline(acc, top=True, min_pitch=55)
            engines["melody"] = "top line of accompaniment"
        else:
            curves["melody"] = (pitch.track_f0(stems["vocals"], sr, 75.0, 1100.0, f0_eng), stems["vocals"])
            melody = pitch.segment_notes(*curves["melody"][0][:2], curves["melody"][0][3], stems["vocals"], sr)
            engines["melody"] = "pitch tracking on harmonic part"
    melody = polyphonic.drop_outliers(melody)
    if not separated:
        acc = _drop_duplicates(acc, melody)

    # ---- 4. bass
    progress("bass", 0.62, "bass line")
    bass: list[Note] = []
    if separated and level["bass"] > 0.08:
        curves["bass"] = (pitch.track_f0(stems["bass"], sr, 30.0, 400.0, f0_eng), stems["bass"])
        bass = pitch.segment_notes(*curves["bass"][0][:2], curves["bass"][0][3], stems["bass"], sr, min_dur=0.08)
        bass = [b for b in bass if b.midi <= 67]
        engines["bass"] = "pitch tracking on bass stem"
    elif not separated and acc:
        bass, acc = polyphonic.skyline(acc, top=False, max_pitch=52)
        engines["bass"] = "bottom line of accompaniment"

    # ---- 5. drums
    progress("drums", 0.7, "drum hits (NMF)")
    hits: list[dict] = []
    if (not separated) or level["drums"] > 0.06:
        hits = drums.transcribe_drums(stems["drums"], sr)
        engines["drums"] = "semi-adaptive NMF"

    # ---- 6. beat grid, meter, key, chords
    progress("rhythm", 0.8, "beats, meter and downbeats")
    firsts = [n.onset for n in melody[:3] + bass[:3] + acc[:3]] + [h["t"] for h in hits[:3]]
    first_onset = min(firsts) if firsts else 0.0
    low_ok = separated and (level["drums"] + level["bass"]) > 0.15
    lines = {"melody": [(n.onset, n.offset - n.onset) for n in melody],
             "bass": [(n.onset, n.offset - n.onset) for n in bass]}
    grid = rhythm.estimate_grid(y, sr, first_onset, y_low=stems["drums"] + stems["bass"] if low_ok else None,
                                y_harm=stems["other"] + stems["bass"] if separated else stems["other"],
                                meter=meter, notes=lines, log=log)
    anchor = [h["t"] for h in hits if h["drum"] in ("kick", "snare") and h["vel"] > 0.4] or \
             [n.onset for n in bass] or [n.onset for n in acc]
    grid = rhythm.calibrate_phase(grid, np.asarray(anchor), log)
    # an onset slightly before a downbeat is an anticipation, not a pickup bar
    step = float(np.median(np.diff(grid.times)))
    bpb = grid.beats_per_bar
    while len(grid.times) > 3 * bpb and grid.times[bpb] <= first_onset + 0.3 * step:
        grid = rhythm.BeatGrid(grid.times[bpb:], bpb, grid.bpm, grid.compound)
    progress("chords", 0.88, "key and chords")
    harm_mix = (stems["other"] + 0.6 * stems["bass"]) if separated else stems["other"]
    hf = harmony.harmony_frames(harm_mix, sr, y_low=(stems["other"] + stems["bass"]) if separated else stems["other"])
    chroma, energy = harmony.pool_frames(hf, grid.times)
    key_profile = chroma.sum(axis=1) if chroma.size else np.ones(12)
    key_profile = key_profile / (key_profile.sum() or 1.0)
    # The tune says a lot about the key, and with little accompaniment (a cappella, voice memos) it is
    # nearly all there is. Use the notes' own pitch classes (from f0, so no overtone bias towards the
    # fifth, which chroma of a voice has), weighted by duration.
    # Only lines that were pitch-tracked count: a melody taken from the top of the accompaniment is
    # already in the chroma, and counting it twice tips e.g. Ab major over to Ab minor.
    tune = np.zeros(12)
    for line, w_line in ((melody, 1.0), (bass, 0.5)):
        if line is melody and "melody" not in curves and not sung or line is bass and "bass" not in curves:
            continue
        for n in line:
            tune[n.midi % 12] += (n.offset - n.onset) * w_line
    if tune.sum() > 0:
        accomp = level["other"] + level["bass"] if separated else 1.0
        w = 0.4 if accomp > 0.3 else 1.0 if accomp > 0.1 else 3.0
        key_profile = key_profile + w * tune / tune.sum()
    tonic, mode = harmony.detect_key(key_profile)
    # re-segment pitch-tracked lines now that tempo and key are known (note-level autotune)
    spb = 60.0 / grid.bpm / float(grid.unit)   # seconds per quarter: note-length rules are tuned in quarters, so a 6/8 beat must not stretch them
    scale = harmony.scale_pcs(tonic, mode)
    if sung:
        melody = polyphonic.drop_outliers([Note(*n) for n in singing.retune(sung, scale)]) or melody
    elif "melody" in curves:
        (t_, f_, _, e_), y_ = curves["melody"]
        melody = polyphonic.drop_outliers(pitch.segment_notes(t_, f_, e_, y_, sr, spb=spb, scale=scale)) or melody
    if "bass" in curves:
        (t_, f_, _, e_), y_ = curves["bass"]
        bass = [b for b in pitch.segment_notes(t_, f_, e_, y_, sr, spb=spb, scale=scale, min_dur=0.08) if b.midi <= 67]
    log(f"notes: melody {len(melody)}, bass {len(bass)}, accompaniment {len(acc)} at {grid.bpm:.0f} bpm")
    lock_auto = harmony.auto_key_lock(tonic, mode, engines, [n.to_list() for n in acc])
    chords = chords_on_grid(grid, hf, [b.onset for b in bass], [b.midi for b in bass],
                            scale if lock_auto else None)
    swing = swing_on_grid(grid, [n.onset for n in melody], [h["t"] for h in hits if h["drum"] == "hat"])

    analysis = {
        "version": 1,
        "title": title or os.path.splitext(os.path.basename(path))[0],
        "duration": round(duration, 3),
        "engines": engines,
        "grid": grid.to_dict(),
        "grid_auto": grid.to_dict(),
        "key": {"tonic": tonic, "mode": mode},
        "key_auto": {"tonic": tonic, "mode": mode},
        "key_lock_auto": lock_auto,
        "swing": swing,
        "chords": chords,
        "parts": {
            "melody": [n.to_list() for n in melody],
            "chords": [n.to_list() for n in acc],
            "bass": [n.to_list() for n in bass],
            "drums": [[round(h["t"], 4), h["drum"], round(h["vel"], 3)] for h in hits],
        },
        "harmony_frames": hf,
        "elapsed_s": round(time.time() - t0, 1),
    }
    progress("analyze", 0.92, f"analysis done in {analysis['elapsed_s']} s")
    return analysis


def chords_on_grid(grid: rhythm.BeatGrid, hf: dict, bass_on: list[float], bass_midi: list[int],
                   scale: set[int] | None = None) -> list[dict]:
    chroma, energy = harmony.pool_frames(hf, grid.times)
    bass_pc = None
    if bass_on:
        bass_pc = np.full(chroma.shape[1], -1)
        for b, m in zip(grid.to_beats(bass_on), bass_midi):
            k = int(np.floor(b + 0.25))
            if 0 <= k < len(bass_pc):
                bass_pc[k] = m % 12
    return harmony.recognize_chords(chroma, energy, grid.beats_per_bar, bass_pc, float(grid.unit), scale,
                                    harmony.pool_low(hf, grid.times))


def set_key(analysis: dict, tonic: int | None = None, mode: str | None = None, lock: bool | None = None,
            lock_auto: bool = False, reset: bool = False) -> dict:
    """The reader's key correction: another key and/or notes locked to it (lock_auto: let it decide
    again). Chords are re-read from the stored harmony curve, with only the key's chords if locked."""
    a = dict(analysis)
    a.setdefault("key_auto", dict(analysis["key"]))
    if reset:
        a["key"] = dict(a["key_auto"])
        a.pop("key_lock", None)
    else:
        if tonic is not None:
            a["key"] = {"tonic": int(tonic) % 12, "mode": mode or a["key"]["mode"]}
        elif mode is not None:
            a["key"] = dict(a["key"], mode=mode)
        if lock_auto:
            a.pop("key_lock", None)
        elif lock is not None:
            a["key_lock"] = bool(lock)
    k = a["key"]
    a["key_lock_auto"] = harmony.auto_key_lock(k["tonic"], k["mode"], a["engines"], a["parts"]["chords"])
    return apply_grid(a, rhythm.BeatGrid.from_dict(a["grid"]))


def swing_on_grid(grid: rhythm.BeatGrid, melody_on: list[float], hat_on: list[float]) -> bool:
    """Swung 8ths (estimated on full-resolution onsets); compound meters are written as they sound."""
    if grid.compound:
        return False
    all_on = np.concatenate([grid.to_beats(melody_on) if melody_on else [], grid.to_beats(hat_on) if hat_on else []])
    return rhythm.detect_swing(all_on) if len(all_on) else False


def regrid(analysis: dict, time_sig: str | None = None, shift: int = 0) -> dict:
    """The reader's correction: same notes and pulse, another time signature and/or bar 1 moved by
    `shift` 8th notes. Chords are re-read on the new beats from the stored harmony curve."""
    grid = rhythm.BeatGrid.from_dict(analysis["grid"])
    return apply_grid(analysis, rhythm.regrid(grid, time_sig, shift, analysis["duration"]))


def apply_grid(analysis: dict, new: rhythm.BeatGrid) -> dict:
    """Put an analysis on another beat grid: chords and swing are re-read for it."""
    grid = rhythm.BeatGrid.from_dict(analysis["grid"])
    a = dict(analysis)
    a["grid"] = new.to_dict()
    P = analysis["parts"]
    if analysis.get("harmony_frames"):
        a["chords"] = chords_on_grid(new, analysis["harmony_frames"], [n[0] for n in P["bass"]], [n[2] for n in P["bass"]],
                                     harmony.lock_scale(analysis))
    else:   # older analyses: move the chord changes to the nearest new beat
        t = grid.to_time([c["start"] for c in analysis["chords"]] + [analysis["chords"][-1]["end"]]) if analysis["chords"] else []
        b = np.round(new.to_beats(t)).astype(int) if len(t) else []
        a["chords"] = [dict(c, start=int(max(0, b[i])), end=int(max(0, b[i + 1]))) for i, c in enumerate(analysis["chords"])
                       if b[i + 1] > b[i]]
    a["swing"] = swing_on_grid(new, [n[0] for n in P["melody"]], [h[0] for h in P["drums"] if h[1] == "hat"])
    return a


def librosa_midi_hz(m: float) -> float:
    return float(440.0 * 2 ** ((m - 69) / 12))
