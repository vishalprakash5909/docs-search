# Claude notes: docs-search (port 8327)
- Native Python service (no Docker): code in `src/docs_search/`, venv `.venv` (python 3.14) on the drive, model in `/Volumes/Expansion/models/embeddinggemma-biomed`
  (not in git), index `/Volumes/Expansion/databases/family-docs-search/index.sqlite` (rebuildable, delete = full re-index).
- Read-only toward Paperless. Never add PUT/PATCH/DELETE calls. Secrets: only through `vault/bin/with-secrets apps/family-docs --` (ADMIN_BOOT_PASSWORD); never print or write them.
- Hugging Face token (only for re-downloading the model): `vault/bin/with-secrets apps/final-attire -- ...` (HF_TOKEN). Never print it.
- dtype is bfloat16 or float32 only, never float16. Changing EMBED_DIM or the model needs `POST /sync?full=true`.
- Permission filter lives in `permissions.py` and fails closed. Any change needs a test in `tests/test_core.py`.
- Every user-facing answer built on these results must keep the not-medical-advice line.
- Phase status and decisions: `claude/memory/apps/8327-docs-search/MEMORY.md`. Phases 2-3 (docs-tools page, launchd agent, Vini helper) are NOT built; Claude does not install launchd agents, Vi runs the install command.
- Keep README, docs/SETUP.md, .env.example and the guide PDF current; publish with `scripts/github/publish-app.sh 8327-docs-search`.
