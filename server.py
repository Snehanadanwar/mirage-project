"""MIRAGE web app: a FastAPI server for the redesigned interface in web/.

    .venv/bin/python server.py          ->  http://127.0.0.1:7860   (this computer only)

The detectors, forensic pipeline and report are the same as in app.py (Gradio); this file only adds
JSON endpoints and serves the static front end. Security:
  * listens on 127.0.0.1 by default (MIRAGE_HOST overrides; inside a Hugging Face Space SPACE_ID -> 0.0.0.0);
  * accepts only Host headers for this machine, so other websites cannot reach it through DNS rebinding;
  * every request that changes something needs the header X-MIRAGE: 1, which a cross-site form cannot send;
  * uploads are capped at 25 MB, stored under names chosen by the server and deleted right after analysis;
  * strict Content-Security-Policy: scripts only from this server, no inline scripts.
"""
import os
import threading
import webbrowser

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from mirage.service import EXTENSIONS, AnalysisError, Service, save_upload

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
MAX_UPLOAD = 25 * 1024 * 1024
PORT = int(os.environ.get("PORT", os.environ.get("MIRAGE_PORT", 7860)))


def server_host():
    """Loopback by default. Inside a Hugging Face Space container the Space's HTTPS proxy is the entry point."""
    if os.environ.get("MIRAGE_HOST"):
        return os.environ["MIRAGE_HOST"]
    return "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"


HOST = server_host()
LOCAL_NAMES = {"127.0.0.1", "localhost", "[::1]"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "media-src 'self' blob:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
       "frame-ancestors 'none'; form-action 'self'")

svc = Service()
app = FastAPI(title="MIRAGE", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].lower()
    if HOST in ("127.0.0.1", "localhost") and host not in LOCAL_NAMES:
        return Response("Forbidden host", status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if request.headers.get("x-mirage") != "1":
            return JSONResponse({"detail": "Missing X-MIRAGE header"}, status_code=403)
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_UPLOAD + 1024 * 1024:
            return JSONResponse({"detail": "File is larger than 25 MB."}, status_code=413)
    resp = await call_next(request)
    resp.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                         "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                         "Permissions-Policy": "camera=(), geolocation=(), microphone=(self)"})
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# ----------------------------------------------------------------------------- API
@app.get("/api/status")
def status():
    return svc.status()


@app.post("/api/analyze")
def analyze(modality: str = Form(...), text: str = Form(None), transcript: str = Form(None),
            file: UploadFile = File(None)):
    path = ext = None
    try:
        if modality != "text":
            if file is None or not file.filename:
                raise AnalysisError("Please choose a file first.")
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in EXTENSIONS.get(modality, set()):
                allowed = ", ".join(sorted(e.lstrip(".").upper() for e in EXTENSIONS.get(modality, set())))
                raise AnalysisError(f"This file type is not supported here. Use: {allowed}.")
            path = save_upload(file.file, ext, MAX_UPLOAD)
        name = os.path.basename(file.filename)[:120] if file is not None and file.filename else None
        return svc.analyze(modality, text=text, file_path=path, filename=name, ext=ext,
                           transcript=(transcript or "").strip()[:2000] or None)
    except AnalysisError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if path and os.path.exists(path):
            os.remove(path)  # the upload is not kept: only the results are


@app.get("/api/history")
def history():
    return {"items": svc.history(), "saving": svc.settings["save_history"]}


@app.get("/api/history/{rid}")
def get_record(rid: str):
    try:
        return svc.get(rid)
    except KeyError:
        raise HTTPException(status_code=404, detail="This analysis is no longer available.")


@app.delete("/api/history/{rid}")
def delete_record(rid: str):
    try:
        return {"deleted": svc.delete(rid)}
    except KeyError:
        raise HTTPException(status_code=404, detail="Not found.")


@app.delete("/api/history")
def clear_history():
    try:
        return {"deleted": svc.clear()}
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))


@app.get("/api/stats")
def stats():
    return svc.stats()


@app.put("/api/settings")
async def put_settings(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Expected an object.")
    try:
        return svc.update_settings(body)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))


def _report(rid, printable=False, download=False):
    try:
        html = svc.report(rid)
    except KeyError:
        raise HTTPException(status_code=404, detail="Report not found.")
    if printable:  # the browser's print dialog saves it as PDF (no extra PDF library needed on the laptop)
        html = html.replace("</body>", '<script src="/static/js/print.js"></script></body>')
    headers = {"Content-Disposition": f'attachment; filename="MIRAGE_report_{rid[:8]}.html"'} if download else {}
    return HTMLResponse(html, headers=headers)


@app.get("/report/{rid}")
def report(rid: str, download: int = 0):
    return _report(rid, download=bool(download))


@app.get("/report/{rid}/print")
def report_print(rid: str):
    return _report(rid, printable=True)


# ----------------------------------------------------------------------------- front end
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))


@app.get("/favicon.ico")
def favicon():
    return FileResponse(os.path.join(WEB, "favicon.svg"), media_type="image/svg+xml")


if __name__ == "__main__":
    import uvicorn

    svc.load_in_background()
    url = f"http://127.0.0.1:{PORT}" if HOST in ("127.0.0.1", "0.0.0.0", "localhost") else f"http://{HOST}:{PORT}"
    print(f"MIRAGE is starting: open {url} (models load in the background, the page shows when they are ready)")
    if os.environ.get("MIRAGE_OPEN_BROWSER") == "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
