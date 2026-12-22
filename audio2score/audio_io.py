"""Loading audio from files or links, and source separation (Demucs, with an HPSS fallback)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from typing import Callable

import librosa
import numpy as np

# Homebrew tools (ffmpeg, deno for YouTube) even when launched without a login shell's PATH
for _d in ("/opt/homebrew/bin", "/usr/local/bin"):
    if os.path.isdir(_d) and _d not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + _d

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


NATIVE_EXTS = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".aif", ".aiff"}   # libsndfile reads these directly
MAX_LINK_SECONDS = 15 * 60


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg") or next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
                                           if os.path.exists(p)), None)


def normalize_audio(path: str) -> str:
    """Convert anything ffmpeg understands (iPhone voice memos .m4a, YouTube .webm/.opus, video files...)
    to a 44.1 kHz stereo WAV next to it. Formats that libsndfile reads natively are left alone."""
    ext = os.path.splitext(path)[1].lower()
    if ext in NATIVE_EXTS:
        return path
    ff = ffmpeg_path()
    if not ff:
        raise AudioError(f"{ext or 'This'} files need ffmpeg: run `brew install ffmpeg`.")
    out = os.path.join(os.path.dirname(path), "source.wav")
    if os.path.abspath(out) == os.path.abspath(path):
        out = os.path.join(os.path.dirname(path), "source_converted.wav")
    proc = subprocess.run([ff, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
                           "-vn", "-ac", "2", "-ar", "44100", "-t", str(MAX_LINK_SECONDS * 2), out],
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not os.path.exists(out):
        raise AudioError("Could not read that file: " + (proc.stderr.strip().splitlines() or ["unknown error"])[-1])
    if os.path.abspath(path) != os.path.abspath(out):
        os.remove(path)
    return out


YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def youtube_id(url: str) -> str | None:
    """The video id of a YouTube link (watch, youtu.be, shorts, live, embed, music/m. hosts), else None."""
    try:
        u = urllib.parse.urlparse(url.strip())
    except ValueError:
        return None
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.").removeprefix("music.")
    if host == "youtu.be":
        vid = u.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "youtube-nocookie.com"):
        q = urllib.parse.parse_qs(u.query).get("v")
        parts = u.path.strip("/").split("/")
        vid = q[0] if q else (parts[1] if len(parts) > 1 and parts[0] in ("shorts", "live", "embed", "v") else "")
    else:
        return None
    return vid if YT_ID.match(vid or "") else None


def notube_link(url: str) -> str | None:
    """noTube's converter page with this YouTube video filled in (their youtube.com -> notube.net trick).
    The person converts and downloads it there themselves; HowsItGo never drives that site."""
    vid = youtube_id(url)
    return f"https://notube.net/watch?v={vid}" if vid else None


def fetch_url(url: str, dest_dir: str, log: Callable[[str], None] = print) -> tuple[str, str | None]:
    """Download a direct audio link, or a YouTube (or other yt-dlp supported) page.
    Returns (path, title-from-the-page or None)."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https"):
        raise AudioError("Only http(s) links are supported.")
    ext = os.path.splitext(parts.path)[1].lower()
    os.makedirs(dest_dir, exist_ok=True)
    if ext in AUDIO_EXTS:
        out = os.path.join(dest_dir, "source" + ext)
        req = urllib.request.Request(url, headers={"User-Agent": "HowsItGo/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
            total = 0
            while chunk := r.read(1 << 16):
                total += len(chunk)
                if total > MAX_DOWNLOAD:
                    raise AudioError("Download is larger than 300 MB.")
                f.write(chunk)
        return out, None
    try:
        import yt_dlp  # type: ignore
    except ImportError as e:
        raise AudioError("That link isn't a direct audio file, and yt-dlp isn't installed "
                         "(`.venv/bin/pip install yt-dlp`).") from e

    def too_long(info, *, incomplete=False):
        d = info.get("duration")
        if d and d > MAX_LINK_SECONDS:
            return f"That video is {d / 60:.0f} minutes long; the limit is {MAX_LINK_SECONDS // 60}."
        return None

    opts = {"format": "bestaudio/best", "outtmpl": os.path.join(dest_dir, "download.%(ext)s"),
            "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True, "match_filter": too_long,
            "ffmpeg_location": ffmpeg_path()}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None or info.get("_type") == "playlist":
                raise AudioError("That link is a playlist; paste a link to a single video.")
            path = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e).replace("ERROR: ", "")
        raise AudioError(f"Couldn't get audio from that link: {msg}") from e
    if not os.path.exists(path):
        cands = [f for f in os.listdir(dest_dir) if f.startswith("download.")]
        if not cands:
            raise AudioError("Couldn't get audio from that link" + (f": {too_long(info)}" if too_long(info) else "."))
        path = os.path.join(dest_dir, cands[0])
    return path, info.get("title")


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
