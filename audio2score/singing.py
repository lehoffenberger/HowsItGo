"""Sung notes from a vocal track with GAME (Generative Adaptive MIDI Extractor, openvpi), a model trained
to turn singing into notes: where each note starts and ends, and its pitch.

Hand-written rules that cut a pitch curve into notes struggle to tell a quick run (G-F-E sung as a
slide) from a scoop into one note, and to split a pitch repeated on new syllables. GAME learned both
from labelled singing. On a published cover of "Lost in the Ocean" it found the written melody far
better than the rule-based segmenter (pitch sequence 0.59 -> 0.75, see README "Accuracy").

GAME sings back the pitch it hears, so a singer drifting flat stays flat; `retune` follows that drift
phrase by phrase using the key, the same idea as pitch._phrase_offsets.

The ONNX model (~180 MB) is downloaded on first use into ~/.cache/howsitgo (or $HOWSITGO_MODELS).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np

MODEL = "GAME-1.0.3-medium-onnx"
URL = "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip"
SHA256 = "5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8"
PARTS = ("encoder", "segmenter", "estimator", "dur2bd", "bd2dur")
# the model authors' defaults (infer.py): 8 D3PM steps, thresholds 0.2, boundary radius 20 ms
STEPS, BOUNDARY_THRESHOLD, PRESENCE_THRESHOLD, RADIUS_S = 8, 0.2, 0.2, 0.02

_sessions: dict | None = None


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def model_dir() -> str:
    root = os.environ.get("HOWSITGO_MODELS") or os.path.join(os.path.expanduser("~"), ".cache", "howsitgo")
    return os.path.join(root, MODEL)


def ensure_model(log=print) -> str:
    """The model folder, downloading and checking it the first time."""
    d = model_dir()
    if all(os.path.exists(os.path.join(d, f"{p}.onnx")) for p in PARTS):
        return d
    os.makedirs(os.path.dirname(d), exist_ok=True)
    log(f"downloading the singing transcription model (GAME, ~180 MB) to {os.path.dirname(d)}")
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=os.path.dirname(d))
    os.close(fd)
    try:
        h = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != SHA256:
            raise RuntimeError("the downloaded model doesn't match its checksum")
        with zipfile.ZipFile(tmp) as z:
            staging = tempfile.mkdtemp(dir=os.path.dirname(d))
            z.extractall(staging)
        src = os.path.join(staging, MODEL)
        if os.path.exists(d):
            shutil.rmtree(d)
        os.replace(src, d)
        shutil.rmtree(staging, ignore_errors=True)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return d


def _load(log=print) -> dict:
    global _sessions
    if _sessions is None:
        import onnxruntime as ort
        d = ensure_model(log)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # Core ML was slower than the CPU for these models (dynamic shapes), so the CPU it is
        _sessions = {p: ort.InferenceSession(os.path.join(d, f"{p}.onnx"), opts, providers=["CPUExecutionProvider"])
                     for p in PARTS}
        with open(os.path.join(d, "config.json")) as f:
            _sessions["config"] = json.load(f)
    return _sessions


def transcribe(y: np.ndarray, sr: int, log=print) -> list[tuple[float, float, float, float]]:
    """Notes sung in a vocal track: (onset s, offset s, MIDI pitch as a float, loudness 0-1)."""
    import librosa
    from ._slicer import Slicer
    S = _load(log)
    cfg = S["config"]
    msr = int(cfg["samplerate"])
    w = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=msr) if sr != msr else np.asarray(y, np.float32)
    chunks = Slicer(sr=msr, threshold=-40., min_length=1000, min_interval=200, max_sil_kept=100).slice(w)
    lang = np.array([0], np.int64)                       # 0 = universal: no assumption about the language
    radius = np.array(round(RADIUS_S / cfg["timestep"]), np.int64)
    ts = [i / STEPS for i in range(STEPS)]
    notes = []
    for c in chunks:
        x = c["waveform"].astype(np.float32)[None]
        if x.shape[1] < msr * 0.1:
            continue
        dur = np.array([x.shape[1] / msr], np.float32)
        x_seg, x_est, mask_t = S["encoder"].run(None, {"waveform": x, "duration": dur})
        known = S["dur2bd"].run(None, {"durations": dur[None], "maskT": mask_t})[0]
        bd = known
        for t in ts:   # D3PM sampling: each step refines the previous step's boundaries
            feed = {"x_seg": x_seg, "known_boundaries": known, "prev_boundaries": bd, "t": np.array([t], np.float32),
                    "maskT": mask_t, "threshold": np.array(BOUNDARY_THRESHOLD, np.float32), "radius": radius}
            if cfg.get("languages"):
                feed["language"] = lang
            bd = S["segmenter"].run(None, feed)[0]
        durs, mask_n = S["bd2dur"].run(None, {"boundaries": bd, "maskT": mask_t})
        pres, scores = S["estimator"].run(None, {"x_est": x_est, "boundaries": bd, "maskT": mask_t, "maskN": mask_n,
                                                 "threshold": np.array(PRESENCE_THRESHOLD, np.float32)})
        on = float(c["offset"])
        for d, p, s, m in zip(durs[0], pres[0], scores[0], mask_n[0]):
            if not m:
                break
            if p and d > 0:
                notes.append([on, on + float(d), float(s)])
            on += float(d)
    # loudness of each note in the vocal track (for how important a note is when levels thin the tune)
    vel = []
    for a, b, _ in notes:
        seg = y[int(a * sr):max(int(a * sr) + 1, int(b * sr))]
        vel.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    vmax = max(vel) if vel and max(vel) > 0 else 1.0
    return [(a, b, m, float(np.sqrt(v / vmax))) for (a, b, m), v in zip(notes, vel)]


def retune(notes, scale: set[int], max_shift: float = 0.8, follow: float = 0.08, centre: float = 0.03,
           gap: float = 0.35) -> list[tuple[float, float, int, float]]:
    """Float pitches -> MIDI notes, following a singer's drifting tuning: per phrase (notes less than
    `gap` s apart) the shift that puts its notes on the key's scale (weighted by length), preferring a
    shift close to the previous phrase's and to zero. Without it a phrase sung 0.5 flat rounds badly."""
    phrases: list[list] = []
    for n in notes:
        if phrases and n[0] - phrases[-1][-1][1] < gap:
            phrases[-1].append(n)
        else:
            phrases.append([n])
    sc = np.array(sorted(scale), float)
    deltas = np.arange(-max_shift, max_shift + 1e-9, 0.02)
    out, prev = [], 0.0
    for ph in phrases:
        p = np.array([n[2] for n in ph], float)
        w = np.array([max(n[1] - n[0], 1e-3) for n in ph], float)
        pc = (p[None, :] - deltas[:, None]) % 12
        dist = np.abs((pc[..., None] - sc + 6) % 12 - 6).min(axis=-1)
        cost = (np.minimum(dist, 0.5) ** 2 * w).sum(1) / w.sum() + follow * (deltas - prev) ** 2 + centre * deltas ** 2
        prev = float(deltas[int(np.argmin(cost))])
        out += [(n[0], n[1], int(round(n[2] - prev)), n[3]) for n in ph]
    return out
