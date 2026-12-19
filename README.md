# docs-search (port 8327)

Meaning-based ("semantic") search for the Family Docs archive (Paperless-ngx, port 8304).
Typing "thyroid" or "sugar test" finds the TSH and HbA1c reports even when those words are not on the page.
It only **finds and ranks** records. It never interprets them and gives no medical advice.

- Engine: Google `embeddinggemma-biomed` (text path, about 270M active parameters), run **locally**. Nothing leaves the Mac, no cost.
- Keyword leg: SQLite FTS5 (BM25). Results are fused with the vector leg by reciprocal rank fusion, because vectors are weak on exact numbers and names.
- Read-only toward Paperless (GET requests only; the only POST is the login token exchange).
- Who sees what: each search carries the asker's email; documents they may not open in Paperless are dropped
  (private = owner only; superusers get no bypass unless `ADMIN_SEES_ALL=1`; unknown email = nothing).
  `scope=family` (voice on the Mac) returns only what the whole family group may open.
- Memory: model loads on the first request and unloads after 5 idle minutes; the indexer refuses to start when free memory is low.
- Listens on 127.0.0.1 only. Public access, if any, goes through docs-tools behind Cloudflare Access.

## Run
```bash
/Volumes/Expansion/apps/8327-docs-search/bin/run.sh            # foreground, 127.0.0.1:8327
curl -s "http://127.0.0.1:8327/search?q=thyroid&email=you@example.com"
curl -s -XPOST http://127.0.0.1:8327/sync                      # index now (also automatic every 30 min)
```
API: `GET /health`, `GET /search?q=&email=&scope=user|family&limit=&mode=hybrid|vector|keyword`, `POST /sync?full=true`.

## Test and benchmark
```bash
cd /Volumes/Expansion/apps/8327-docs-search && .venv/bin/python -m pytest -q     # fake embedder, no model needed
.venv/bin/python bench/run.py                                                    # keyword vs vector vs hybrid
```
See `docs/SETUP.md` (new machine) and `docs/Docs-Search-Guide.pdf`. The model weights are never committed (Google HAI-DEF terms).
