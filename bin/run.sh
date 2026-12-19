#!/bin/bash
# Start docs-search in the foreground (127.0.0.1:8327). The Paperless password is injected from the vault, never printed.
# Used by hand and (phase 2) by the launchd agent.
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
export VOL1="${VOL1:-/Volumes/Expansion}"
export PYTHONPATH="$APP/src"
export HF_HOME="$VOL1/cache/docs-search/hf" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1   # weights are local; never reach out
export TOKENIZERS_PARALLELISM=false
[ -f "$APP/.env.local" ] && set -a && source "$APP/.env.local" && set +a
exec "$VOL1/vault/bin/with-secrets" apps/family-docs -- "$APP/.venv/bin/python" -m docs_search.app
