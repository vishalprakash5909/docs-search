"""Command line: sync, rebuild, search, status.  Run through vault/bin/with-secrets apps/family-docs -- for sync/rebuild."""
import argparse
import json

from .config import Settings
from .embedder import ModelEmbedder
from .paperless import Paperless
from .search import search
from .store import Store
from .sync import sync


def main(argv=None):
    p = argparse.ArgumentParser(prog="docs-search")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync"); sub.add_parser("rebuild"); sub.add_parser("status")
    q = sub.add_parser("search"); q.add_argument("query"); q.add_argument("--email"); q.add_argument("--scope", default="user")
    q.add_argument("--mode", default="hybrid"); q.add_argument("--limit", type=int, default=5)
    a = p.parse_args(argv)
    s = Settings(); st = Store(s.index_path)
    emb = ModelEmbedder(s.model_path, s.dtype, s.device, s.dim, s.idle_unload_s)
    if a.cmd in ("sync", "rebuild"):
        print(json.dumps(sync(st, Paperless(s.paperless_url, s.paperless_user, public_url=s.public_url), emb, s, full=a.cmd == "rebuild")))
    elif a.cmd == "search":
        print(json.dumps(search(st, emb, s, a.query, a.email, a.scope, a.limit, a.mode), indent=1))
    else:
        print(json.dumps({**st.counts(), "last_sync_ok": st.get_meta("last_sync_ok")}))


if __name__ == "__main__":
    main()
