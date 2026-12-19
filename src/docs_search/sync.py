"""Incremental index sync from Paperless (read-only). Deleted documents are dropped; unchanged ones are skipped."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from . import memory
from .chunking import doc_chunks, fts_body, model_input
from .config import Settings
from .store import Store

_run_lock = threading.Lock()


class LowMemory(RuntimeError):
    pass


def sync(store: Store, paperless, embedder, s: Settings, full: bool = False, mem_probe=memory.free_mb) -> dict:
    """One sync run. full=True clears the index first. Raises LowMemory if the Mac is short on RAM."""
    if not _run_lock.acquire(blocking=False):
        return {"skipped": "another sync is running"}
    try:
        if not memory.enough(s.min_free_mb, mem_probe):
            raise LowMemory(f"free memory below {s.min_free_mb} MB, not starting")
        t0 = time.time()
        if full:
            store.clear()
        d = paperless.directory()
        store.set_directory(d["users"], d["groups"])
        remote = paperless.all_ids()
        gone = store.doc_ids() - remote
        for i in gone:
            store.delete_doc(i)
        since = store.get_meta("last_modified")
        added = updated = chunks_n = 0
        newest = since
        for doc in paperless.documents(since):
            had = store.doc_modified(doc["id"]) is not None
            if had and store.doc_modified(doc["id"]) == doc["modified"]:
                continue  # unchanged (boundary document returned again)
            parts = doc_chunks(doc, s.chunk_words, s.chunk_overlap)
            vecs = embedder.embed_docs([model_input(doc, c) for c in parts])
            store.upsert_doc(doc, parts, [fts_body(doc, c) for c in parts], vecs)
            chunks_n += len(parts)
            updated += had
            added += not had
            if doc["modified"] and (newest is None or doc["modified"] > newest):
                newest = doc["modified"]
        if newest:
            store.set_meta("last_modified", newest)
        store.set_meta("last_sync_ok", time.strftime("%Y-%m-%dT%H:%M:%S"))
        res = {"added": added, "updated": updated, "deleted": len(gone), "chunks": chunks_n,
               "seconds": round(time.time() - t0, 1), **store.counts()}
        store.set_meta("last_result", json.dumps(res))
        return res
    finally:
        _run_lock.release()


def heartbeat(s: Settings, store: Store, ok: bool, detail: str = "", model_loaded: bool = False):
    try:
        os.makedirs(os.path.dirname(s.heartbeat_path), exist_ok=True)
        with open(s.heartbeat_path, "w") as f:
            json.dump({"app": "docs-search", "ok": ok, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "detail": detail,
                       "last_sync_ok": store.get_meta("last_sync_ok"), "model_loaded": model_loaded, **store.counts()}, f)
    except OSError:
        pass


def alert(s: Settings, text: str):
    """Telegram alert through the existing alert CLI (deduped there). Failures here are ignored."""
    if os.path.exists(s.alert_cli):
        try:
            subprocess.run([s.alert_cli, text], timeout=30, capture_output=True)
        except Exception:
            pass
