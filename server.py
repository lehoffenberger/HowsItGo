"""Local web app: upload / link / record audio, transcribe it, and practice with the player.

  .venv/bin/python server.py            # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from audio2score import audio_io, pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, "library")
STATIC = os.path.join(ROOT, "static")
os.makedirs(LIB, exist_ok=True)

app = FastAPI(title="audio-to-sheet")
jobs: "queue.Queue[tuple[str, dict]]" = queue.Queue()
ID_RE = re.compile(r"^[0-9a-z]{12}$")
LEVEL_RE = re.compile(r"^(master|hard|medium|easy|beginner)$")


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
                write_status(d, message="downloading")
                src = audio_io.fetch_url(opts["url"], d)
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
        out.append({"id": pid, **{k: st.get(k) for k in ("title", "state", "progress", "message", "created")}})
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
    opts: dict = {"engine": engine, "meter": int(meter) if meter in ("3", "4") else None}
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
        default_title = os.path.splitext(os.path.basename(url.split("?")[0]))[0] or "Link"
    opts["title"] = title.strip() or default_title
    write_status(d, state="queued", progress=0.0, message="waiting in queue", title=opts["title"],
                 created=time.time(), source=os.path.basename(opts.get("source", "")))
    jobs.put((pid, opts))
    return {"id": pid}


@app.get("/api/pieces/{pid}")
def get_status(pid: str):
    with open(os.path.join(piece_dir(pid), "status.json")) as f:
        return json.load(f)


@app.get("/api/pieces/{pid}/score.json")
def get_score(pid: str):
    p = os.path.join(piece_dir(pid), "score.json")
    if not os.path.exists(p):
        raise HTTPException(404, "not ready")
    return FileResponse(p, media_type="application/json")


@app.get("/api/pieces/{pid}/{level}.musicxml")
def get_musicxml(pid: str, level: str):
    if not LEVEL_RE.match(level):
        raise HTTPException(404)
    p = os.path.join(piece_dir(pid), f"{level}.musicxml")
    if not os.path.exists(p):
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
    shutil.rmtree(piece_dir(pid))
    return JSONResponse({"ok": True})


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
