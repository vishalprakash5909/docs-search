"""SQLite index: documents, chunks (+ vectors as float32 blobs), a keyword (FTS5) table and the Paperless user directory."""
from __future__ import annotations

import json
import os
import sqlite3
import threading

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, title TEXT, person TEXT, treatment TEXT, record_type TEXT, record_date TEXT, doctor TEXT,
  owner INTEGER, view_users TEXT, view_groups TEXT, modified TEXT, link TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  ord INTEGER, text TEXT, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT, email TEXT, is_superuser INTEGER, groups TEXT);
CREATE TABLE IF NOT EXISTS groups(id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._cache = None  # (chunk ids, doc ids, matrix)

    # --- meta
    def get_meta(self, key, default=None):
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_meta(self, key, value):
        with self.lock, self.db:
            self.db.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    # --- documents
    def doc_ids(self) -> set[int]:
        return {r["id"] for r in self.db.execute("SELECT id FROM docs")}

    def doc_modified(self, doc_id: int):
        r = self.db.execute("SELECT modified FROM docs WHERE id=?", (doc_id,)).fetchone()
        return r["modified"] if r else None

    def delete_doc(self, doc_id: int):
        with self.lock, self.db:
            self.db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id=?)", (doc_id,))
            self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        self._cache = None

    def upsert_doc(self, doc: dict, chunks: list[str], bodies: list[str], vecs: np.ndarray):
        assert len(chunks) == len(bodies) == len(vecs)
        with self.lock:
            self.delete_doc(doc["id"])
            with self.db:
                self.db.execute(
                    "INSERT INTO docs(id,title,person,treatment,record_type,record_date,doctor,owner,view_users,view_groups,modified,link)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc["id"], doc.get("title"), doc.get("person"), doc.get("treatment"), doc.get("record_type"),
                     doc.get("record_date"), doc.get("doctor"), doc.get("owner"), json.dumps(sorted(doc.get("view_users") or [])),
                     json.dumps(sorted(doc.get("view_groups") or [])), doc.get("modified"), doc.get("link")))
                for i, (t, b, v) in enumerate(zip(chunks, bodies, vecs)):
                    cur = self.db.execute("INSERT INTO chunks(doc_id,ord,text,vec) VALUES(?,?,?,?)",
                                          (doc["id"], i, t, np.asarray(v, dtype=np.float32).tobytes()))
                    self.db.execute("INSERT INTO fts(rowid,body) VALUES(?,?)", (cur.lastrowid, b))
        self._cache = None

    def get_doc(self, doc_id: int):
        r = self.db.execute("SELECT * FROM docs WHERE id=?", (doc_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["view_users"] = set(json.loads(d["view_users"] or "[]"))
        d["view_groups"] = set(json.loads(d["view_groups"] or "[]"))
        return d

    def all_docs(self) -> list[dict]:
        return [self.get_doc(r["id"]) for r in self.db.execute("SELECT id FROM docs")]

    def counts(self) -> dict:
        q = lambda s: self.db.execute(s).fetchone()[0]
        return {"documents": q("SELECT COUNT(*) FROM docs"), "chunks": q("SELECT COUNT(*) FROM chunks")}

    def clear(self):
        with self.lock, self.db:
            for t in ("fts", "chunks", "docs"):
                self.db.execute(f"DELETE FROM {t}")
            self.db.execute("DELETE FROM meta WHERE key IN ('last_modified','last_sync_ok')")
        self._cache = None

    # --- vectors
    def matrix(self):
        """(chunk_ids, doc_ids, matrix) with one row per chunk; cached until the next write."""
        with self.lock:
            if self._cache is None:
                rows = self.db.execute("SELECT id, doc_id, vec FROM chunks ORDER BY id").fetchall()
                if rows:
                    m = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
                else:
                    m = np.zeros((0, 1), dtype=np.float32)
                self._cache = (np.array([r["id"] for r in rows], dtype=np.int64),
                               np.array([r["doc_id"] for r in rows], dtype=np.int64), m)
            return self._cache

    def chunk_text(self, chunk_id: int) -> str:
        r = self.db.execute("SELECT text FROM chunks WHERE id=?", (int(chunk_id),)).fetchone()
        return r["text"] if r else ""

    # --- user directory (copied from Paperless at sync time)
    def set_directory(self, users: list[dict], groups: list[dict]):
        with self.lock, self.db:
            self.db.execute("DELETE FROM users"); self.db.execute("DELETE FROM groups")
            for u in users:
                self.db.execute("INSERT INTO users VALUES(?,?,?,?,?)",
                                (u["id"], u.get("username"), (u.get("email") or "").lower(), int(bool(u.get("is_superuser"))),
                                 json.dumps(sorted(u.get("groups") or []))))
            for g in groups:
                self.db.execute("INSERT INTO groups VALUES(?,?)", (g["id"], g["name"]))

    def user_by_email(self, email: str):
        r = self.db.execute("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
        if not r:
            return None
        return {"id": r["id"], "email": r["email"], "is_superuser": bool(r["is_superuser"]), "groups": set(json.loads(r["groups"]))}

    def group_id(self, name: str):
        r = self.db.execute("SELECT id FROM groups WHERE name=?", (name,)).fetchone()
        return r["id"] if r else None
