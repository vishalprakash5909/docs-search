"""Embedding model wrapper: loaded on demand, unloaded after an idle period. Also the fake used by tests."""
from __future__ import annotations

import gc
import hashlib
import re
import threading
import time
from typing import Callable, Protocol

import numpy as np


class Embedder(Protocol):
    dim: int
    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def unload_if_idle(self) -> bool: ...


def _norm(m: np.ndarray, dim: int) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)[..., :dim]  # Matryoshka cut, then renormalise in float32
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.maximum(n, 1e-9)).astype(np.float32)


class ModelEmbedder:
    """google/embeddinggemma-biomed via sentence-transformers, text path only (no vision/audio encoders).
    Loads on the first call, unloads `idle_s` seconds after the last one (call unload_if_idle() periodically)."""

    def __init__(self, path: str, dtype: str = "bfloat16", device: str = "cpu", dim: int = 768,
                 idle_s: int = 300, clock: Callable[[], float] = time.monotonic):
        if dtype not in ("float32", "bfloat16"):
            raise ValueError("dtype must be float32 or bfloat16")
        self.path, self.dtype, self.device, self.dim, self.idle_s, self._clock = path, dtype, device, dim, idle_s, clock
        self._model = None
        self._last = 0.0
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        import torch
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(
            self.path, device=self.device,
            model_kwargs={"torch_dtype": getattr(torch, self.dtype)},
            config_kwargs={"vision_config": None, "audio_config": None})

    def _use(self):
        if self._model is None:
            self._load()
        self._last = self._clock()
        return self._model

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            out = self._use().encode(texts, batch_size=8, convert_to_numpy=True, normalize_embeddings=False)
            self._last = self._clock()
        return _norm(out, self.dim)

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            out = self._use().encode([text], prompt_name="SearchQuery", convert_to_numpy=True)
            self._last = self._clock()
        return _norm(out, self.dim)[0]

    def unload_if_idle(self) -> bool:
        with self._lock:
            if self._model is not None and self._clock() - self._last >= self.idle_s:
                self._model = None
                gc.collect()
                try:
                    import torch
                    if hasattr(torch, "mps") and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                except Exception:
                    pass
                return True
        return False


class FakeEmbedder:
    """Deterministic bag-of-words hash embedder for unit tests: texts sharing words score higher. No model needed."""

    def __init__(self, dim: int = 64, synonyms: dict[str, str] | None = None):
        self.dim, self.synonyms, self.calls = dim, synonyms or {}, 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            w = self.synonyms.get(w, w)
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_docs(self, texts):
        self.calls += len(texts)
        return _norm(np.array([self._vec(t) for t in texts]).reshape(len(texts), self.dim), self.dim)

    def embed_query(self, text):
        return _norm(self._vec(text), self.dim)

    def unload_if_idle(self):
        return False
