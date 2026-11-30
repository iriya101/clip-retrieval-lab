"""Incremental, local SQLite library for Photo Recall."""

import hashlib
import io
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock, Thread

import numpy as np
import torch
from PIL import Image, ImageOps

from encode import CLIPEncoder, MODEL_ID, MODEL_REV
from retrieval import RetrievalAdapters
from search import EXTENSIONS

PAGE_SIZE = 24
SCAN_BATCH_SIZE = 24
PHOTO_COLUMNS = "id, path, width, height, modified"
SCHEMA = """
CREATE TABLE IF NOT EXISTS library (id INTEGER PRIMARY KEY CHECK (id = 1), root TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS photo (
    id TEXT PRIMARY KEY, root TEXT NOT NULL, path TEXT NOT NULL,
    modified INTEGER NOT NULL, size INTEGER NOT NULL, encoder TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, thumb BLOB NOT NULL, vector BLOB NOT NULL,
    UNIQUE(root, path)
);
CREATE INDEX IF NOT EXISTS photo_root_date ON photo(root, modified DESC, path);
"""


def photo_id(root, relative):
    return hashlib.sha256(f"{root}\0{relative}".encode("utf-8")).hexdigest()[:32]


def read_photo(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    thumb = image.copy()
    thumb.thumbnail((560, 420), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    thumb.save(buffer, "JPEG", quality=83, optimize=True)
    image.thumbnail((720, 720), Image.Resampling.LANCZOS)
    return image, width, height, buffer.getvalue()


def visible_photo(row, score=None):
    return {
        "id": row["id"], "name": Path(row["path"]).name, "path": row["path"],
        "width": row["width"], "height": row["height"], "modified": row["modified"] // 1_000_000,
        "score": score,
    }


class PhotoLibrary:
    def __init__(self, cache, device, checkpoint=None):
        cache.mkdir(parents=True, exist_ok=True)
        self.database = cache / "index.sqlite3"
        self.device = device
        self.checkpoint = checkpoint
        self.model_lock = Lock()
        self.scan_lock = Lock()
        self.encoder = None
        self.adapters = None
        adapter_rev = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else "base"
        self.encoder_key = f"{MODEL_REV}/{adapter_rev}"
        self.scan = {"running": False, "phase": "idle"}
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def active_root(db):
        row = db.execute("SELECT root FROM library WHERE id = 1").fetchone()
        return row["root"] if row else None

    def status(self):
        with self.scan_lock:
            scan = dict(self.scan)
        with closing(self.connect()) as db:
            root = self.active_root(db)
            count = db.execute(
                "SELECT count(*) FROM photo WHERE root = ? AND encoder = ?",
                (root, self.encoder_key),
            ).fetchone()[0]
        return {"root": root, "count": count, "scan": scan}

    def set_scan(self, **changes):
        with self.scan_lock:
            self.scan.update(changes)

    def start(self, path):
        root = Path(path).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Choose a folder containing photos.")
        with self.scan_lock:
            if self.scan["running"]:
                raise RuntimeError("A folder is already being indexed.")
            self.scan = {
                "running": True, "phase": "discovering", "target": str(root), "processed": 0,
                "total": 0, "reused": 0, "updated": 0, "skipped": 0, "removed": 0,
            }
        Thread(target=self.scan_folder, name="photo-indexer", args=(root,), daemon=True).start()

    def prepare_model(self):
        if self.encoder is not None:
            return
        try:
            encoder = CLIPEncoder(self.device, local_files_only=True)
        except OSError:
            encoder = CLIPEncoder(self.device)
        if self.checkpoint:
            checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if (checkpoint["model"], checkpoint["model_revision"], checkpoint["dim"]) != (
                MODEL_ID, MODEL_REV, encoder.dim,
            ):
                raise ValueError("The adapter weights do not match this encoder.")
            adapters = RetrievalAdapters(checkpoint["dim"], checkpoint["rank"])
            adapters.load_state_dict(checkpoint["weights"])
            self.adapters = adapters.eval()
        self.encoder = encoder

    @torch.inference_mode()
    def features(self, values, kind):
        with self.model_lock:
            self.prepare_model()
            vectors = getattr(self.encoder, kind)(values)
            if self.adapters is not None:
                adapter = self.adapters.image if kind == "images" else self.adapters.text
                vectors = adapter(vectors)
            return vectors.numpy()

    @staticmethod
    def discover(root):
        def fail(error):
            raise error

        paths = []
        for parent, dirs, files in os.walk(root, onerror=fail):
            dirs[:] = [
                name for name in dirs
                if not (Path(parent) / name).is_symlink()
                and not getattr(Path(parent) / name, "is_junction", lambda: False)()
            ]
            for name in files:
                path = Path(parent) / name
                if path.suffix.lower() in EXTENSIONS and not path.is_symlink():
                    paths.append(path)
        return sorted(paths)

    def scan_folder(self, root):
        try:
            paths = self.discover(root)
            self.set_scan(total=len(paths), phase="indexing")
            with closing(self.connect()) as db, db:
                previous = {
                    row["path"]: (row["modified"], row["size"], row["encoder"])
                    for row in db.execute("SELECT path, modified, size, encoder FROM photo WHERE root = ?",
                                          (str(root),))
                }
                db.execute("BEGIN")
                seen, queued = set(), []
                reused = skipped = updated = 0
                for position, path in enumerate(paths, 1):
                    relative = path.relative_to(root).as_posix()
                    try:
                        if not path.resolve(strict=True).is_relative_to(root):
                            raise OSError("Path outside the selected folder")
                        stat = path.stat()
                        stamp = (stat.st_mtime_ns, stat.st_size, self.encoder_key)
                        if previous.get(relative) == stamp:
                            seen.add(relative)
                            reused += 1
                        else:
                            image, width, height, thumb = read_photo(path)
                            after = path.stat()
                            if (after.st_mtime_ns, after.st_size) != stamp[:2]:
                                raise OSError("File changed during the scan")
                            queued.append((relative, stamp, image, width, height, thumb))
                            seen.add(relative)
                    except (OSError, ValueError, Image.DecompressionBombError):
                        skipped += 1

                    if len(queued) >= SCAN_BATCH_SIZE:
                        updated += self.save_batch(db, root, queued)
                        queued.clear()
                    if position % SCAN_BATCH_SIZE == 0:
                        self.set_scan(processed=reused + skipped + updated,
                                      reused=reused, skipped=skipped, updated=updated)

                if queued:
                    updated += self.save_batch(db, root, queued)
                removed = previous.keys() - seen
                db.executemany("DELETE FROM photo WHERE root = ? AND path = ?",
                               ((str(root), path) for path in removed))
                db.execute("INSERT OR REPLACE INTO library(id, root) VALUES (1, ?)", (str(root),))
            self.set_scan(running=False, phase="done", processed=len(paths), reused=reused,
                          updated=updated, skipped=skipped, removed=len(removed))
        except Exception as error:
            self.set_scan(running=False, phase="error", error=str(error))

    def save_batch(self, db, root, queued):
        if self.encoder is None:
            self.set_scan(phase="loading-model")
        vectors = self.features([entry[2] for entry in queued], "images")
        self.set_scan(phase="indexing")
        rows = (
            (photo_id(root, relative), str(root), relative, *stamp,
             width, height, thumb, vector.astype("<f4", copy=False).tobytes())
            for (relative, stamp, _, width, height, thumb), vector in zip(queued, vectors)
        )
        db.executemany("INSERT OR REPLACE INTO photo VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        return len(queued)

    def browse(self, offset):
        with closing(self.connect()) as db:
            root = self.active_root(db)
            params = (root, self.encoder_key)
            rows = db.execute(
                f"SELECT {PHOTO_COLUMNS} FROM photo WHERE root = ? AND encoder = ? "
                "ORDER BY modified DESC, path LIMIT ? OFFSET ?",
                (*params, PAGE_SIZE, offset),
            ).fetchall()
            total = db.execute(
                "SELECT count(*) FROM photo WHERE root = ? AND encoder = ?", params,
            ).fetchone()[0]
        return {"items": [visible_photo(row) for row in rows], "total": total}

    def search(self, query, offset):
        with closing(self.connect()) as db:
            root = self.active_root(db)
            rows = db.execute(
                f"SELECT {PHOTO_COLUMNS}, vector FROM photo WHERE root = ? AND encoder = ? ORDER BY path",
                (root, self.encoder_key),
            ).fetchall()
        if not rows:
            return {"items": [], "total": 0}
        vector = self.features([query], "texts")[0]
        gallery = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
        scores = gallery @ vector
        indices = np.argsort(-scores, kind="stable")[offset:offset + PAGE_SIZE]
        return {"items": [visible_photo(rows[i], round(float(scores[i]), 4)) for i in indices],
                "total": len(rows)}

    def media(self, identity):
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT root, path, modified, size, thumb FROM photo "
                "WHERE id = ? AND root = ? AND encoder = ?",
                (identity, self.active_root(db), self.encoder_key),
            ).fetchone()
