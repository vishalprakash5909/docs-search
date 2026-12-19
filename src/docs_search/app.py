"""docs-search HTTP service (127.0.0.1 only). Run: vault/bin/with-secrets apps/family-docs -- .venv/bin/python -m docs_search.app"""
from __future__ import annotations

import hmac
import threading
import time

from fastapi import FastAPI, Header, HTTPException, Query, Request

from . import __version__
from .config import Settings
from .embedder import Embedder, ModelEmbedder
from .paperless import Paperless
from .search import MODES, search
from .store import Store
from .sync import LowMemory, alert, heartbeat, sync

DISCLAIMER = "Search results only. This is not medical advice; ask the doctor about what a report means."


def create_app(s: Settings | None = None, store: Store | None = None, embedder: Embedder | None = None,
               paperless=None, background: bool = True) -> FastAPI:
    s = s or Settings()
    store = store or Store(s.index_path)
    embedder = embedder or ModelEmbedder(s.model_path, s.dtype, s.device, s.dim, s.idle_unload_s)
    paperless = paperless or Paperless(s.paperless_url, s.paperless_user, public_url=s.public_url)
    app = FastAPI(title="docs-search", version=__version__)
    state = {"fails": 0, "last_error": None}

    def run_sync(full=False):
        try:
            res = sync(store, paperless, embedder, s, full=full)
            state.update(fails=0, last_error=None)
            heartbeat(s, store, True, "sync ok", getattr(embedder, "loaded", False))
            return res
        except LowMemory as e:
            state["last_error"] = str(e)  # not a failure: try again next time
            heartbeat(s, store, True, str(e), getattr(embedder, "loaded", False))
            return {"skipped": str(e)}
        except Exception as e:
            state["fails"] += 1
            state["last_error"] = f"{type(e).__name__}: {e}"[:300]
            heartbeat(s, store, False, state["last_error"], getattr(embedder, "loaded", False))
            if state["fails"] in (3, 12):
                alert(s, f"docs-search: index sync failed {state['fails']} times ({type(e).__name__}). Search still works on the old index.")
            raise

    def guard(key: str | None):
        if s.api_key and not hmac.compare_digest(key or "", s.api_key):
            raise HTTPException(401, "bad key")

    def local_only(req: Request):
        if req.client and req.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(403, "local only")

    @app.get("/health")
    def health():
        return {"ok": True, "version": __version__, "model_loaded": getattr(embedder, "loaded", None), **store.counts(),
                "last_sync_ok": store.get_meta("last_sync_ok"), "last_error": state["last_error"], "fails": state["fails"]}

    @app.get("/search")
    def do_search(req: Request, q: str = Query(..., max_length=500), email: str | None = None, scope: str = "user",
                  limit: int = Query(10, ge=1, le=50), mode: str = "hybrid", x_search_key: str | None = Header(None)):
        local_only(req); guard(x_search_key)
        if scope not in ("user", "family") or mode not in MODES:
            raise HTTPException(400, "bad scope or mode")
        res = search(store, embedder, s, q, email, scope, limit, mode)
        return {"query": q, "scope": scope, "count": len(res), "results": res, "disclaimer": DISCLAIMER}

    @app.post("/sync")
    def do_sync(req: Request, full: bool = False, x_search_key: str | None = Header(None)):
        local_only(req); guard(x_search_key)
        try:
            return run_sync(full)
        except Exception as e:
            raise HTTPException(502, f"{type(e).__name__}: {e}"[:300])

    if background:
        def loop():
            idle_last_sync = 0.0
            while True:
                time.sleep(30)
                try:
                    embedder.unload_if_idle()
                    if s.auto_sync and time.time() - idle_last_sync >= s.sync_interval_min * 60:
                        idle_last_sync = time.time()
                        run_sync()
                except Exception:
                    pass
        threading.Thread(target=loop, daemon=True, name="docs-search-loop").start()
    app.state.run_sync = run_sync
    return app


def main():
    import uvicorn
    s = Settings()
    uvicorn.run(create_app(s), host=s.host, port=s.port, log_level="info")


if __name__ == "__main__":
    main()
