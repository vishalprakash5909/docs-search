# Setup on a new machine (docs-search)

1. Drive mounted at `/Volumes/Expansion` (or set `VOL1`). Family Docs (Paperless) reachable at `http://127.0.0.1:8304`; OpenBao unsealed.
2. Python 3.14 venv on the drive and dependencies (pinned in `requirements.txt`):
   ```bash
   cd /Volumes/Expansion/apps/8327-docs-search && /opt/homebrew/bin/python3.14 -m venv .venv
   PIP_CACHE_DIR=/Volumes/Expansion/cache/docs-search/pip .venv/bin/pip install -r requirements.txt
   ```
3. Model (needs a free Hugging Face account that accepted the Gemma/HAI-DEF terms on the model page, token in the vault `apps/final-attire` field `HF_TOKEN`):
   ```bash
   cd /Volumes/Expansion && HF_HOME=/Volumes/Expansion/cache/docs-search/hf vault/bin/with-secrets apps/final-attire -- \
     apps/8327-docs-search/.venv/bin/python -c "import os;from huggingface_hub import snapshot_download as d;d('google/embeddinggemma-biomed',token=os.environ['HF_TOKEN'],local_dir='/Volumes/Expansion/models/embeddinggemma-biomed')"
   ```
   Do not commit or share the weights. Modified copies must be marked as modified (HAI-DEF terms).
4. Check: `.venv/bin/python -m pytest -q`, then `bin/run.sh` and `curl http://127.0.0.1:8327/health`.
5. First index: `curl -XPOST http://127.0.0.1:8327/sync?full=true`. Needs Paperless password from the vault (`apps/family-docs`, injected by `bin/run.sh`).
6. Optional settings (model path, dtype, port, intervals, permission rules): copy `env.local.example` to `.env.local`. Defaults need no file.
7. Not yet installed: launchd agent, docs-tools page, Vini helper (phases 2-3).
