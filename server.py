"""HowsItGo? web app: upload / link / record audio, transcribe it, and practice with the player.

  .venv/bin/python server.py            # this Mac only: http://127.0.0.1:8000
  .venv/bin/python server.py --phone    # also your phone on the same Wi-Fi, or anywhere via Tailscale (QR code)

Phone mode opens the server to the local network, so every request from another device must
carry a secret access key (kept in .access_key; the QR link sets it as a cookie once).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import traceback
import uuid

import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from audio2score import LEVELS, audio_io, levels, lyrics, pipeline
from audio2score.rhythm import TIME_SIGS

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, "library")
STATIC = os.path.join(ROOT, "static")
os.makedirs(LIB, exist_ok=True)

app = FastAPI(title="HowsItGo?")
jobs: "queue.Queue[tuple[str, dict]]" = queue.Queue()
ID_RE = re.compile(r"^[0-9a-z]{12}$")
LEVEL_RE = re.compile(r"^(master|hard|medium|easy)$")

# ---------------------------------------------------------------- phone mode / access key
PHONE_MODE = False
KEY_FILE = os.path.join(ROOT, ".access_key")
COOKIE = "howsitgo_key"
PUBLIC_PATHS = ("/static/manifest.webmanifest", "/static/icons/")
# A request relayed by a proxy on this Mac (tailscale serve) arrives from 127.0.0.1 but is not local.
PROXY_HEADERS = ("x-forwarded-for", "tailscale-user-login", "forwarded")


def access_key() -> str:
    if not os.path.exists(KEY_FILE):
        with open(KEY_FILE, "w") as f:
            f.write(secrets.token_urlsafe(12))
        os.chmod(KEY_FILE, 0o600)
    with open(KEY_FILE) as f:
        return f.read().strip()


LOCKED_PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<body style="background:#070a12;color:#e8e3d3;font:16px system-ui;display:grid;place-items:center;height:90vh;text-align:center">
<div><h2>HowsItGo?</h2><p>This receiver is locked.<br>Scan the QR code shown in the terminal on your Mac.</p></div>"""


def is_local(request: Request) -> bool:
    """From this Mac itself, not relayed by a proxy on it."""
    return bool(request.client and request.client.host in ("127.0.0.1", "::1")
                and not any(h in request.headers for h in PROXY_HEADERS))


@app.middleware("http")
async def require_key(request: Request, call_next):
    if not PHONE_MODE or is_local(request):
        return await call_next(request)
    path = request.url.path
    if path.startswith(PUBLIC_PATHS):
        return await call_next(request)
    key = access_key()
    given = request.query_params.get("key")
    if given is not None and secrets.compare_digest(given, key):
        resp = RedirectResponse("/", status_code=303)
        resp.set_cookie(COOKIE, key, max_age=365 * 86400, httponly=True, samesite="lax")
        return resp
    if secrets.compare_digest(request.cookies.get(COOKIE, ""), key):
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse({"detail": "locked"}, status_code=401)
    return HTMLResponse(LOCKED_PAGE, status_code=401)


APP_FILES = ("/", "/listen", "/static/app.js", "/static/field.js", "/static/listen.js", "/static/style.css",
             "/static/index.html", "/static/listen.html", "/static/manifest.webmanifest")


@app.middleware("http")
async def revalidate_app_files(request: Request, call_next):
    """The app's own files change between versions: make browsers (and home-screen apps) check for a
    new copy each time. Unchanged files still come back as a cheap 304. Vendored libraries stay cached."""
    resp = await call_next(request)
    if request.url.path in APP_FILES:
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def piece_dir(pid: str) -> str:
    if not ID_RE.match(pid):
        raise HTTPException(404, "no such piece")
    d = os.path.join(LIB, pid)
    if not os.path.isdir(d):
        raise HTTPException(404, "no such piece")
    return d


def write_status(d: str, **kw) -> None:
    path = os.path.join(d, "status.json")
    st = {}
    if os.path.exists(path):
        with open(path) as f:
            st = json.load(f)
    st.update(kw, updated=time.time())
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def worker() -> None:
    while True:
        pid, opts = jobs.get()
        d = os.path.join(LIB, pid)
        try:
            write_status(d, state="running", progress=0.01, message="starting")
            src = opts.get("source")
            if opts.get("url"):
                write_status(d, message="downloading audio from the link", progress=0.01)
                try:
                    src, page_title = audio_io.fetch_url(opts["url"], d)
                except audio_io.AudioError as e:
                    fb = audio_io.notube_link(opts["url"])   # YouTube said no: offer noTube instead
                    gone = ("minutes long", "playlist", "is unavailable", "Private video", "been removed")
                    if fb and not any(g in str(e) for g in gone):
                        write_status(d, fallback=fb)
                    raise
                if page_title and not opts.get("title_given"):
                    opts["title"] = page_title
                    write_status(d, title=page_title)
            write_status(d, message="converting audio")
            src = audio_io.normalize_audio(src)
            write_status(d, source=os.path.basename(src))

            def prog(stage, frac, msg):
                if frac >= 0:
                    write_status(d, progress=round(frac, 3), stage=stage, message=msg)

            pipeline.run(src, d, engine=opts.get("engine", "auto"), title=opts.get("title"), progress=prog,
                         meter=opts.get("meter"))
            write_status(d, state="done", progress=1.0, message="ready")
        except Exception as e:  # report to the UI
            traceback.print_exc()
            write_status(d, state="error", message=str(e))
        finally:
            jobs.task_done()


threading.Thread(target=worker, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/listen")
def listen_page():
    """Live key & chord finder: runs entirely in the browser."""
    return FileResponse(os.path.join(STATIC, "listen.html"))


@app.get("/api/phone")
def phone_links(request: Request):
    """The phone links and their QR codes, for the Phone button. Only the Mac itself may ask."""
    if not is_local(request):
        raise HTTPException(404)
    if not PHONE_MODE:
        return {"phone_mode": False}
    import qrcode
    import qrcode.image.svg

    def link(base: str | None):
        if not base:
            return None
        url = f"{base}/?key={access_key()}"
        svg = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathFillImage, box_size=10, border=2)
        return {"base": base, "qr": svg.to_string(encoding="unicode")}

    port = request.url.port or 8000
    lan = lan_addresses()
    return {"phone_mode": True, "wifi": link(f"http://{lan[0]}:{port}" if lan else None),
            "away": link(tailscale_url(port))}


@app.get("/api/pieces")
def list_pieces():
    out = []
    for pid in os.listdir(LIB):
        d = os.path.join(LIB, pid)
        sp = os.path.join(d, "status.json")
        if not ID_RE.match(pid) or not os.path.exists(sp):
            continue
        with open(sp) as f:
            st = json.load(f)
        out.append({"id": pid, **{k: st.get(k) for k in ("title", "state", "progress", "message", "created", "fallback", "title_given")}})
    out.sort(key=lambda p: p.get("created") or 0, reverse=True)
    return out


@app.post("/api/pieces")
async def create_piece(file: UploadFile | None = File(None), url: str = Form(""), title: str = Form(""),
                       engine: str = Form("auto"), meter: str = Form("")):
    if engine not in ("auto", "classic"):
        raise HTTPException(400, "engine must be auto or classic")
    if not file and not url.strip():
        raise HTTPException(400, "send a file or a url")
    pid = uuid.uuid4().hex[:12]
    d = os.path.join(LIB, pid)
    os.makedirs(d)
    opts: dict = {"engine": engine, "meter": meter if meter in TIME_SIGS else None}
    if file:
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in audio_io.AUDIO_EXTS:
            ext = ".wav" if (file.content_type or "").endswith("wav") else ext or ".bin"
        src = os.path.join(d, "source" + ext)
        with open(src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        opts["source"] = src
        default_title = os.path.splitext(file.filename or "Recording")[0]
    else:
        opts["url"] = url.strip()
        default_title = ("YouTube video" if audio_io.youtube_id(url) else
                         os.path.splitext(os.path.basename(url.split("?")[0]))[0] or "Link")
    return _queue(pid, opts, title, default_title)


def _queue(pid: str, opts: dict, title: str, default_title: str) -> dict:
    d = os.path.join(LIB, pid)
    opts["title"] = title.strip() or default_title
    opts["title_given"] = bool(title.strip())
    write_status(d, state="queued", progress=0.0, message="waiting in queue", title=opts["title"],
                 title_given=opts["title_given"], created=time.time(),
                 source=os.path.basename(opts.get("source", "")),
                 job={k: opts.get(k) for k in ("engine", "meter", "url")})
    jobs.put((pid, opts))
    return {"id": pid}


def resume_interrupted() -> None:
    """Jobs that were queued or running when the server stopped start again from the beginning."""
    found = []
    for pid in os.listdir(LIB):
        d = os.path.join(LIB, pid)
        sp = os.path.join(d, "status.json")
        if not ID_RE.match(pid) or not os.path.exists(sp):
            continue
        try:
            with open(sp) as f:
                st = json.load(f)
        except (OSError, ValueError):
            continue
        if st.get("state") in ("queued", "running"):
            found.append((st.get("created") or 0, pid, st))
    for _, pid, st in sorted(found, reverse=True):   # newest first
        d = os.path.join(LIB, pid)
        job = st.get("job") or {}
        opts = {"engine": job.get("engine") or "auto", "meter": job.get("meter"), "title": st.get("title"),
                "title_given": True}
        src = os.path.join(d, st.get("source") or "")
        if st.get("source") and os.path.isfile(src):
            opts["source"] = src
        elif job.get("url"):
            opts["url"] = job["url"]
            opts["title_given"] = bool(st.get("title_given"))
        else:
            write_status(d, state="error", message="interrupted when the server stopped; please add it again")
            continue
        write_status(d, state="queued", progress=0.0, message="waiting in queue (restarted)")
        jobs.put((pid, opts))
        print(f"  resuming: {st.get('title')}")


# ---------------------------------------------------------------- the Downloads folder (this Mac only)
# After a link fails and you download the MP3 yourself (e.g. from noTube), the page on the Mac watches
# ~/Downloads for it and imports it, so you don't have to find and upload the file.
DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")


@app.get("/api/downloads/latest")
def latest_download(request: Request, since: float = 0):
    """The newest audio file in ~/Downloads that arrived at or after `since` (epoch seconds)."""
    if not is_local(request):
        raise HTTPException(404)
    best = None
    try:
        with os.scandir(DOWNLOADS) as it:
            for e in it:
                if not e.is_file() or os.path.splitext(e.name)[1].lower() not in audio_io.AUDIO_EXTS:
                    continue   # unfinished downloads (.crdownload, Safari's .download folders) are skipped
                st = e.stat()
                t = max(st.st_mtime, getattr(st, "st_birthtime", 0))
                if t >= since and (best is None or t > best["time"]):
                    best = {"name": e.name, "time": t, "size": st.st_size}
    except OSError:
        raise HTTPException(403, "HowsItGo can't read your Downloads folder")
    return {"file": best}


@app.post("/api/downloads/import")
def import_download(request: Request, body: dict = Body(...)):
    """Transcribe a file from ~/Downloads (named by latest_download)."""
    if not is_local(request):
        raise HTTPException(404)
    name = os.path.basename(str(body.get("name") or ""))
    path = os.path.join(DOWNLOADS, name)
    ext = os.path.splitext(name)[1].lower()
    if not name or ext not in audio_io.AUDIO_EXTS or not os.path.isfile(path):
        raise HTTPException(404, "no such audio file in Downloads")
    engine = body.get("engine") if body.get("engine") in ("auto", "classic") else "auto"
    meter = body.get("meter") if body.get("meter") in TIME_SIGS else None
    pid = uuid.uuid4().hex[:12]
    d = os.path.join(LIB, pid)
    os.makedirs(d)
    src = os.path.join(d, "source" + ext)
    shutil.copyfile(path, src)
    stem = os.path.splitext(name)[0]
    stem = re.sub(r"\s*[\(\[](official.*?|lyrics?.*?|audio|mp3|hq|hd)[\)\]]\s*", " ", stem, flags=re.I).strip() or stem
    return _queue(pid, {"engine": engine, "meter": meter, "source": src}, str(body.get("title") or ""), stem)


@app.get("/api/pieces/{pid}")
def get_status(pid: str):
    with open(os.path.join(piece_dir(pid), "status.json")) as f:
        return json.load(f)


@app.get("/api/pieces/{pid}/score.json")
def get_score(pid: str):
    d = piece_dir(pid)
    p = os.path.join(d, "score.json")
    if not os.path.exists(p):
        raise HTTPException(404, "not ready")
    with open(p) as f:
        score = json.load(f)
    if score.get("format") != pipeline.SCORE_FORMAT and os.path.exists(os.path.join(d, "analysis.json")):
        with piece_lock(pid):   # made by an older version: rebuild it the new way
            score = pipeline.refresh(d)
        threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


# MusicXML is rebuilt on demand after a meter correction (one level at a time, ~1-3 s each)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def piece_lock(pid: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(pid, threading.Lock())


def ensure_musicxml(pid: str, level: str) -> str | None:
    d = piece_dir(pid)
    p = os.path.join(d, f"{level}.musicxml")
    with piece_lock(pid):
        if not os.path.exists(p):
            ap = os.path.join(d, "analysis.json")
            st = json.load(open(os.path.join(d, "status.json")))
            if st.get("state") != "done" or not os.path.exists(ap):
                return None
            with open(ap) as f:
                pipeline.write_musicxml(json.load(f), d, level)
    return p


@app.post("/api/pieces/{pid}/grid")
def set_grid(pid: str, body: dict = Body(...)):
    """Meter / bar-line correction: {"time_sig": "6/8"}, {"shift": 1} (8th notes, + = later), {"reset": true}."""
    d = piece_dir(pid)
    ts = body.get("time_sig")
    if ts is not None and ts not in TIME_SIGS:
        raise HTTPException(400, f"time_sig must be one of {', '.join(TIME_SIGS)}")
    try:
        shift = int(body.get("shift", 0))
    except (TypeError, ValueError):
        raise HTTPException(400, "shift must be a whole number of 8th notes")
    if abs(shift) > 24:
        raise HTTPException(400, "shift is in 8th notes; at most 24")
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    with piece_lock(pid):
        score = pipeline.regrid(d, ts, shift, bool(body.get("reset")), musicxml=False)

    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


@app.post("/api/pieces/{pid}/key")
def set_key(pid: str, body: dict = Body(...)):
    """Key correction: {"tonic": 0-11, "mode": "major"|"minor"}, {"lock": true|false|"auto"}, {"reset": true}."""
    d = piece_dir(pid)
    kw: dict = {"reset": bool(body.get("reset"))}
    if body.get("tonic") is not None:
        try:
            kw["tonic"] = int(body["tonic"])
        except (TypeError, ValueError):
            raise HTTPException(400, "tonic is a pitch class, 0 (C) to 11 (B)")
        if not 0 <= kw["tonic"] < 12:
            raise HTTPException(400, "tonic is a pitch class, 0 (C) to 11 (B)")
    if body.get("mode") is not None:
        if body["mode"] not in ("major", "minor"):
            raise HTTPException(400, "mode must be major or minor")
        kw["mode"] = body["mode"]
    lock = body.get("lock")
    if lock == "auto":
        kw["lock_auto"] = True
    elif lock is not None:
        if not isinstance(lock, bool):
            raise HTTPException(400, 'lock must be true, false or "auto"')
        kw["lock"] = lock
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    with piece_lock(pid):
        score = pipeline.rekey(d, musicxml=False, **kw)
    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


@app.post("/api/pieces/{pid}/accompaniment")
def set_accompaniment(pid: str, body: dict = Body(...)):
    """How the piano part is written: {"style": "auto" | "played" | "block" | "arpeggio"}."""
    d = piece_dir(pid)
    style = body.get("style")
    if style not in levels.ACCOMP_STYLES:
        raise HTTPException(400, f"style must be one of {', '.join(levels.ACCOMP_STYLES)}")
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    with piece_lock(pid):
        score = pipeline.rearrange(d, style, musicxml=False)
    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


@app.post("/api/pieces/{pid}/drums")
def set_drums(pid: str, body: dict = Body(...)):
    """How the drum part is written: {"style": "auto" | "played" | "groove" | "off"}."""
    d = piece_dir(pid)
    style = body.get("style")
    if style not in levels.DRUM_STYLES:
        raise HTTPException(400, f"style must be one of {', '.join(levels.DRUM_STYLES)}")
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    with piece_lock(pid):
        score = pipeline.redrum(d, style, musicxml=False)
    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


@app.post("/api/pieces/{pid}/transpose")
def set_transpose(pid: str, body: dict = Body(...)):
    """Write the piece in another key: {"semitones": -6..6} (0 = as recorded)."""
    d = piece_dir(pid)
    n = body.get("semitones")
    if not isinstance(n, int) or isinstance(n, bool) or abs(n) > levels.TRANSPOSE_RANGE:
        raise HTTPException(400, f"semitones must be a whole number from -{levels.TRANSPOSE_RANGE} to {levels.TRANSPOSE_RANGE}")
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    with piece_lock(pid):
        score = pipeline.transpose(d, n, musicxml=False)
    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


LYRIC_ACTIONS = ("find", "text", "heard", "remove")


@app.get("/api/pieces/{pid}/lyrics")
def get_lyrics(pid: str):
    """The words under the melody as lines of text, for the reader to correct."""
    d = piece_dir(pid)
    p = os.path.join(d, "analysis.json")
    if not os.path.exists(p):
        raise HTTPException(409, "this piece is not transcribed yet")
    with open(p) as f:
        lyr = json.load(f).get("lyrics") or {}
    return {"source": lyr.get("source"), "text": lyrics.as_text(lyr) if lyr else ""}


@app.post("/api/pieces/{pid}/lyrics")
def set_lyrics(pid: str, body: dict = Body(...)):
    """{"action": "find"} listens for the words (a minute or two the first time); {"action": "text",
    "text": "..."} uses the reader's lyrics on the heard timing; "heard" goes back to the heard words;
    "remove" takes the lyrics away."""
    d = piece_dir(pid)
    action, text = body.get("action"), body.get("text")
    if action not in LYRIC_ACTIONS:
        raise HTTPException(400, f"action must be one of {', '.join(LYRIC_ACTIONS)}")
    if action == "text" and (not isinstance(text, str) or len(text) > 20000):
        raise HTTPException(400, "text must be the lyrics, at most 20000 characters")
    if not os.path.exists(os.path.join(d, "analysis.json")):
        raise HTTPException(409, "this piece is not transcribed yet")
    if action != "remove" and not (lyrics.available() and pipeline.vocals_path(d)):
        raise HTTPException(409, "lyrics need the separated vocal track and faster-whisper (requirements-ml.txt)")
    with piece_lock(pid):
        try:
            score = pipeline.set_lyrics(d, action, text, musicxml=False)
        except ValueError as e:
            raise HTTPException(400, str(e))
    threading.Thread(target=_prebuild, args=(pid,), daemon=True).start()
    return score


def _prebuild(pid: str) -> None:
    for lv in LEVELS:
        try:
            ensure_musicxml(pid, lv)
        except Exception:  # a newer correction or a deletion got there first
            traceback.print_exc()


@app.get("/api/pieces/{pid}/{level}.musicxml")
def get_musicxml(pid: str, level: str):
    if not LEVEL_RE.match(level):
        raise HTTPException(404)
    p = ensure_musicxml(pid, level)
    if not p or not os.path.exists(p):
        raise HTTPException(404, "not ready")
    return FileResponse(p, media_type="application/vnd.recordare.musicxml+xml",
                        filename=f"{level}.musicxml")


@app.get("/api/pieces/{pid}/audio")
def get_audio(pid: str):
    d = piece_dir(pid)
    for f in os.listdir(d):
        if f.startswith("source."):
            return FileResponse(os.path.join(d, f))
    raise HTTPException(404)


@app.delete("/api/pieces/{pid}")
def delete_piece(pid: str):
    d = piece_dir(pid)
    try:
        with open(os.path.join(d, "status.json")) as f:
            state = json.load(f).get("state")
    except (OSError, ValueError):
        state = None
    if state in ("queued", "running"):
        raise HTTPException(409, "it is still being transcribed; delete it when it has finished")
    with piece_lock(pid):
        shutil.rmtree(d)
    return JSONResponse({"ok": True})


app.mount("/static", StaticFiles(directory=STATIC), name="static")

def lan_addresses() -> list[str]:
    addrs = []
    try:
        name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                              timeout=3).stdout.strip()
        if name:
            addrs.append(f"{name}.local")
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the LAN interface
        addrs.insert(0, s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return addrs


def _tailscale(*args: str) -> str:
    for exe in (shutil.which("tailscale"), "/Applications/Tailscale.app/Contents/MacOS/Tailscale"):
        if exe and os.path.exists(exe):
            try:
                return subprocess.run([exe, *args], capture_output=True, text=True, timeout=5).stdout
            except Exception:
                return ""
    return ""


def tailscale_url(port: int) -> str | None:
    """The address that reaches this Mac from your other devices anywhere, if Tailscale is on:
    https://<mac>.<tailnet>.ts.net when `tailscale serve` relays it to this port, else http://100.x.y.z:port."""
    try:
        st = json.loads(_tailscale("status", "--json") or "{}")
    except ValueError:
        return None
    if st.get("BackendState") != "Running":
        return None
    me = st.get("Self") or {}
    dns = (me.get("DNSName") or "").rstrip(".")
    serve = _tailscale("serve", "status", "--json")
    if dns and (f"127.0.0.1:{port}" in serve or f"localhost:{port}" in serve):
        return f"https://{dns}"
    ips = [ip for ip in me.get("TailscaleIPs") or [] if "." in ip]
    return f"http://{ips[0]}:{port}" if ips else None


def print_qr(url: str) -> None:
    try:
        import qrcode
        q = qrcode.QRCode(border=1)
        q.add_data(url)
        q.print_ascii(invert=True)
    except ImportError:
        pass


def main() -> None:
    global PHONE_MODE
    ap = argparse.ArgumentParser(description="HowsItGo? server")
    ap.add_argument("--phone", action="store_true", help="also serve phones/tablets on the same Wi-Fi")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    PHONE_MODE = args.phone
    host = "0.0.0.0" if args.phone else "127.0.0.1"
    print(f"\n  HowsItGo? on this Mac:  http://127.0.0.1:{args.port}")
    if args.phone:
        key = access_key()
        addrs = lan_addresses()
        if addrs:
            url = f"http://{addrs[0]}:{args.port}/?key={key}"
            print(f"  On your phone (same Wi-Fi): {url}")
            for a in addrs[1:]:
                print(f"                         or: http://{a}:{args.port}/?key={key}")
            print_qr(url)
        away = tailscale_url(args.port)
        if away:
            print(f"  Anywhere, with Tailscale on your phone: {away}/?key={key}")
            print_qr(f"{away}/?key={key}")
        if addrs or away:
            print("  Then use Share > Add to Home Screen for an app icon.")
            print("  Anyone without the key gets a locked page. New key: delete .access_key and restart.\n")
    resume_interrupted()
    uvicorn.run(app, host=host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
