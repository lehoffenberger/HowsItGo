"""Loading audio from files or links, and source separation (Demucs, with an HPSS fallback)."""
from __future__ import annotations

import os
import shutil
import urllib.parse
import urllib.request
from typing import Callable

import librosa
import numpy as np

SR = 22050
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aif", ".aiff",
              ".webm", ".mp4", ".wma"}
MAX_DOWNLOAD = 300 * 1024 * 1024


class AudioError(RuntimeError):
    pass


def load_mono(path: str, sr: int = SR, max_seconds: float | None = None) -> np.ndarray:
    try:
        y, _ = librosa.load(path, sr=sr, mono=True, duration=max_seconds)
    except Exception as e:  # audioread/ffmpeg missing for m4a/webm etc.
        ext = os.path.splitext(path)[1].lower()
        hint = "" if shutil.which("ffmpeg") else " Installing ffmpeg (`brew install ffmpeg`) adds support for m4a/aac/webm."
        raise AudioError(f"Could not decode {ext or 'audio'} file: {e}.{hint}") from e
    if len(y) < sr:
        raise AudioError("Audio is shorter than one second.")
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def fetch_url(url: str, dest_dir: str, log: Callable[[str], None] = print) -> str:
    """Download a direct audio link, or (if yt-dlp is installed) a page with audio on it."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https"):
        raise AudioError("Only http(s) links are supported.")
    ext = os.path.splitext(parts.path)[1].lower()
    os.makedirs(dest_dir, exist_ok=True)
    if ext in AUDIO_EXTS:
        out = os.path.join(dest_dir, "source" + ext)
        req = urllib.request.Request(url, headers={"User-Agent": "audio-to-sheet/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
            total = 0
            while chunk := r.read(1 << 16):
                total += len(chunk)
                if total > MAX_DOWNLOAD:
                    raise AudioError("Download is larger than 300 MB.")
                f.write(chunk)
        return out
    try:
        import yt_dlp  # type: ignore
    except ImportError as e:
        raise AudioError("That link isn't a direct audio file. To read audio from web pages, "
                         "`pip install yt-dlp` (and `brew install ffmpeg`) - only for content you "
                         "have the rights to download.") from e
    opts = {"format": "bestaudio/best", "outtmpl": os.path.join(dest_dir, "source.%(ext)s"),
            "noplaylist": True, "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


# --------------------------------------------------------------------------------------
# Source separation
# --------------------------------------------------------------------------------------

def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def separate_demucs(path: str, sr_out: int = SR, max_seconds: float | None = None,
                    log: Callable[[str], None] = print) -> dict[str, np.ndarray]:
    """Split into drums / bass / other / vocals with Hybrid Transformer Demucs."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    wav, _ = librosa.load(path, sr=model.samplerate, mono=False, duration=max_seconds)
    if wav.ndim == 1:
        wav = np.stack([wav, wav])
    wav = wav[:2]
    ref = wav.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) + 1e-8
    x = torch.from_numpy((wav - mean) / std).float()[None]
    devices = (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]
    out = None
    for dev in devices:
        try:
            with torch.no_grad():
                out = apply_model(model, x, shifts=0, split=True, overlap=0.25, device=dev)
            break
        except Exception as e:  # some ops are missing on MPS for some torch versions
            log(f"demucs on {dev} failed ({e}); retrying on cpu")
    if out is None:
        raise RuntimeError("Demucs failed on every device")
    out = out[0].cpu().numpy() * std + mean
    stems = {}
    for i, name in enumerate(model.sources):
        stems[name] = librosa.resample(out[i].mean(0), orig_sr=model.samplerate, target_sr=sr_out).astype(np.float32)
    return stems


def separate_hpss(y: np.ndarray) -> dict[str, np.ndarray]:
    """Classic fallback: harmonic/percussive separation by median filtering the spectrogram."""
    y_h, y_p = librosa.effects.hpss(y, margin=(1.0, 2.0))
    return {"drums": y_p, "bass": y_h, "other": y_h, "vocals": y_h}


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
