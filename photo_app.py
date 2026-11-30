"""Run Photo Recall on localhost so your photos stay on your machine."""

import argparse
import os
import re
import secrets
import subprocess
import sys
import webbrowser
from pathlib import Path
from threading import Lock, Timer

import torch
from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from waitress import create_server

from encode import device_for
from photo_library import PhotoLibrary

ROOT = Path(__file__).resolve().parent


def pick_folder(start):
    import tkinter
    from tkinter import filedialog

    window = tkinter.Tk()
    window.withdraw()
    window.attributes("-topmost", True)
    try:
        folder = filedialog.askdirectory(
            parent=window, initialdir=start or str(Path.home()), mustexist=True,
            title="Choose a photo folder",
        )
        print(folder)
    finally:
        window.destroy()


def create_app(library):
    app = Flask(__name__, static_folder=None, template_folder=str(ROOT))
    app.config.update(TRUSTED_HOSTS=["127.0.0.1", "localhost"], MAX_CONTENT_LENGTH=16_384)
    token = secrets.token_urlsafe(32)
    picker_lock = Lock()

    @app.before_request
    def guard_local_access():
        if request.path.startswith(("/api/", "/photo/")):
            if request.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
                abort(403)
        if request.path.startswith("/api/") and not secrets.compare_digest(
            request.headers.get("X-Photo-Recall", ""), token,
        ):
            abort(403)

    @app.after_request
    def protect_private_files(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        )
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if request.path.endswith("/thumbnail"):
            response.headers["Cache-Control"] = "private, no-cache"
        return response

    @app.get("/")
    def home():
        return render_template("photo_recall.html", token=token)

    @app.get("/assets/<name>")
    def asset(name):
        if name not in {"photo_recall.css", "photo_recall.js"}:
            abort(404)
        return send_file(ROOT / name)

    @app.get("/api/status")
    def status():
        return jsonify(library.status())

    @app.post("/api/pick")
    def choose_folder():
        if not picker_lock.acquire(blocking=False):
            return jsonify(error="The folder picker is already open."), 409
        try:
            process = subprocess.run(
                [sys.executable, str(ROOT / "photo_app.py"), "--pick-folder",
                 library.status()["root"] or ""],
                capture_output=True, encoding="utf-8", timeout=180,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            if process.returncode:
                return jsonify(error="Folder picker unavailable. Paste a folder path instead."), 503
            return jsonify(path=process.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            return jsonify(error="Unable to open the folder picker. Paste a folder path instead."), 503
        finally:
            picker_lock.release()

    @app.post("/api/index")
    def index_folder():
        payload = request.get_json(silent=True) or {}
        path = payload.get("path") if isinstance(payload, dict) else None
        if not isinstance(path, str) or not path.strip() or len(path) > 4_096:
            return jsonify(error="Enter the path to a photo folder."), 400
        try:
            library.start(path.strip().strip('"'))
        except (ValueError, OSError):
            return jsonify(error="That folder is unavailable. Check the path and permissions."), 400
        except RuntimeError as error:
            return jsonify(error=str(error)), 409
        return jsonify(library.status()), 202

    @app.get("/api/photos")
    def browse():
        offset = request.args.get("offset", type=int, default=0)
        return jsonify(library.browse(max(offset, 0)))

    @app.post("/api/search")
    def search():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Enter a description to search."), 400
        query, offset = payload.get("query"), payload.get("offset", 0)
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 240:
            return jsonify(error="Enter a description of up to 240 characters."), 400
        if re.search(r"[\u0400-\u052f]", query):
            return jsonify(error="Use a short English description, such as “a dog on a beach”."), 400
        if not isinstance(offset, int) or offset < 0:
            return jsonify(error="Invalid page."), 400
        if library.status()["scan"]["running"]:
            return jsonify(error="Wait for indexing to finish before searching."), 409
        return jsonify(library.search(query.strip(), offset))

    @app.get("/photo/<identity>/thumbnail")
    def thumbnail(identity):
        row = library.media(identity)
        if row is None:
            abort(404)
        return Response(row["thumb"], mimetype="image/jpeg")

    @app.get("/photo/<identity>/original")
    def original(identity):
        row = library.media(identity)
        if row is None:
            abort(404)
        root = Path(row["root"])
        try:
            path = (root / row["path"]).resolve(strict=True)
            if not path.is_file() or not path.is_relative_to(root):
                abort(404)
            stat = path.stat()
            if (stat.st_mtime_ns, stat.st_size) != (row["modified"], row["size"]):
                abort(409, description="The photo changed. Refresh the folder index.")
        except OSError:
            abort(404)
        return send_file(path, as_attachment=True, download_name=path.name)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="index a folder at startup")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "photo-recall")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--pick-folder", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pick_folder is not None:
        pick_folder(args.pick_folder)
        return
    if not 1 <= args.port <= 65_535 or args.threads < 1:
        parser.error("Provide a valid port and a positive thread count.")
    torch.set_num_threads(args.threads)
    weights = ROOT / "adapters.pt"
    library = PhotoLibrary(args.cache, device_for(args.device), weights if weights.is_file() else None)
    server = create_server(create_app(library), host="127.0.0.1", port=args.port)
    if args.folder:
        library.start(args.folder)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Photo Recall: {url}", flush=True)
    if not args.no_browser:
        Timer(0.35, webbrowser.open, args=(url,)).start()
    server.run()


if __name__ == "__main__":
    main()
