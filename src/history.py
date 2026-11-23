import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path

ENTRY_ID = re.compile(r"^[0-9a-f]{32}$")
SUMMARY_COLUMNS = "id, created_at, file_name, total_lesions, severity, severity_vi, treatment_code, treatment_name, mode, counts"


class HistoryStore:
    def __init__(self, folder, max_entries=200, image_side=1600, thumb_side=360):
        self.folder = Path(folder)
        self.images = self.folder / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.image_side = image_side
        self.thumb_side = thumb_side
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.folder / "history.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute(
                """CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    total_lesions INTEGER NOT NULL,
                    severity INTEGER NOT NULL,
                    severity_vi TEXT NOT NULL,
                    treatment_code TEXT NOT NULL,
                    treatment_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    counts TEXT NOT NULL,
                    result TEXT NOT NULL
                )"""
            )
            self.db.execute("CREATE INDEX IF NOT EXISTS analyses_created ON analyses (created_at DESC)")

    def image_path(self, entry_id):
        return self.images / f"{entry_id}.jpg"

    def thumb_path(self, entry_id):
        return self.images / f"{entry_id}_thumb.jpg"

    def save_pictures(self, entry_id, picture):
        full = picture.copy()
        full.thumbnail((self.image_side, self.image_side))
        full.save(self.image_path(entry_id), "JPEG", quality=90)
        thumb = picture.copy()
        thumb.thumbnail((self.thumb_side, self.thumb_side))
        thumb.save(self.thumb_path(entry_id), "JPEG", quality=82)

    def remove_pictures(self, entry_id):
        self.image_path(entry_id).unlink(missing_ok=True)
        self.thumb_path(entry_id).unlink(missing_ok=True)

    def add(self, picture, result, file_name):
        entry_id = uuid.uuid4().hex
        created_at = datetime.now().isoformat(timespec="seconds")
        self.save_pictures(entry_id, picture)
        treatment = result.get("treatment") or {}
        row = (
            entry_id,
            created_at,
            (file_name or "anh.jpg")[:200],
            int(result.get("total_lesions", 0)),
            int(result.get("severity", 0)),
            str(result.get("severity_vi", "")),
            str(treatment.get("code", "")),
            str(treatment.get("name", "")),
            str(result.get("mode", "accurate")),
            json.dumps(result.get("counts", {}), ensure_ascii=False),
            json.dumps(result, ensure_ascii=False),
        )
        with self.lock:
            with self.db:
                self.db.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
            expired = [
                item["id"]
                for item in self.db.execute(
                    "SELECT id FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?",
                    (self.max_entries,),
                )
            ]
            if expired:
                with self.db:
                    self.db.executemany("DELETE FROM analyses WHERE id = ?", [(item,) for item in expired])
        for item in expired:
            self.remove_pictures(item)
        return entry_id, created_at

    def summarize(self, row):
        summary = dict(row)
        summary["counts"] = json.loads(summary["counts"])
        return summary

    def list(self, limit=8, offset=0):
        with self.lock:
            total = self.db.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            rows = self.db.execute(
                f"SELECT {SUMMARY_COLUMNS} FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return {"total": total, "items": [self.summarize(row) for row in rows]}

    def get(self, entry_id):
        if not ENTRY_ID.match(entry_id):
            return None
        with self.lock:
            row = self.db.execute(
                f"SELECT {SUMMARY_COLUMNS}, result FROM analyses WHERE id = ?", (entry_id,)
            ).fetchone()
        if row is None:
            return None
        entry = self.summarize(row)
        entry["result"] = json.loads(entry["result"])
        return entry

    def exists(self, entry_id):
        if not ENTRY_ID.match(entry_id):
            return False
        with self.lock:
            return self.db.execute("SELECT 1 FROM analyses WHERE id = ?", (entry_id,)).fetchone() is not None

    def delete(self, entry_id):
        if not ENTRY_ID.match(entry_id):
            return False
        with self.lock, self.db:
            removed = self.db.execute("DELETE FROM analyses WHERE id = ?", (entry_id,)).rowcount
        if removed:
            self.remove_pictures(entry_id)
        return bool(removed)

    def clear(self):
        with self.lock:
            ids = [row["id"] for row in self.db.execute("SELECT id FROM analyses")]
            with self.db:
                self.db.execute("DELETE FROM analyses")
        for entry_id in ids:
            self.remove_pictures(entry_id)
        return len(ids)
