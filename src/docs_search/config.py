"""Settings, all from environment variables (no secrets in this file; secrets come from the vault via with-secrets)."""
import os
from dataclasses import dataclass, field

ROOT = os.environ.get("VOL1", "/Volumes/Expansion")


def _b(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    paperless_url: str = field(default_factory=lambda: os.environ.get("PAPERLESS_URL", "http://127.0.0.1:8304"))
    paperless_user: str = field(default_factory=lambda: os.environ.get("PAPERLESS_USER", "boot-admin"))
    model_path: str = field(default_factory=lambda: os.environ.get("EMBED_MODEL", f"{ROOT}/models/embeddinggemma-biomed"))
    # float32 or bfloat16 only: float16 can produce NaN with this model family.
    dtype: str = field(default_factory=lambda: os.environ.get("EMBED_DTYPE", "bfloat16"))
    device: str = field(default_factory=lambda: os.environ.get("EMBED_DEVICE", "cpu"))
    dim: int = field(default_factory=lambda: int(os.environ.get("EMBED_DIM", "768")))  # 768, 512 or 256
    idle_unload_s: int = field(default_factory=lambda: int(os.environ.get("IDLE_UNLOAD_S", "300")))
    index_path: str = field(default_factory=lambda: os.environ.get("INDEX_PATH", f"{ROOT}/databases/family-docs-search/index.sqlite"))
    heartbeat_path: str = field(default_factory=lambda: os.environ.get("HEARTBEAT_PATH", f"{ROOT}/logs/heartbeat/docs-search.json"))
    alert_cli: str = field(default_factory=lambda: os.environ.get("ALERT_CLI", f"{ROOT}/monitoring/alerts/bin/alert"))
    public_url: str = field(default_factory=lambda: os.environ.get("DOCS_PUBLIC_URL", "https://docs.vedas-family.com"))
    chunk_words: int = field(default_factory=lambda: int(os.environ.get("CHUNK_WORDS", "400")))
    chunk_overlap: int = field(default_factory=lambda: int(os.environ.get("CHUNK_OVERLAP", "60")))
    sync_interval_min: int = field(default_factory=lambda: int(os.environ.get("SYNC_INTERVAL_MIN", "30")))
    auto_sync: bool = field(default_factory=lambda: _b("AUTO_SYNC", "1"))
    min_free_mb: int = field(default_factory=lambda: int(os.environ.get("MIN_FREE_MB", "1200")))
    family_group: str = field(default_factory=lambda: os.environ.get("FAMILY_GROUP", "family"))
    # Paperless superusers do NOT see other people's private documents through search unless this is on.
    admin_sees_all: bool = field(default_factory=lambda: _b("ADMIN_SEES_ALL", "0"))
    host: str = field(default_factory=lambda: os.environ.get("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("PORT", "8327")))
    api_key: str = field(default_factory=lambda: os.environ.get("DOCS_SEARCH_KEY", ""))  # optional shared secret

    def __post_init__(self):
        if self.dtype not in ("float32", "bfloat16"):
            raise ValueError("EMBED_DTYPE must be float32 or bfloat16 (never float16)")
        if self.dim not in (768, 512, 256):
            raise ValueError("EMBED_DIM must be 768, 512 or 256")
