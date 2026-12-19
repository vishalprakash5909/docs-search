"""Hybrid search: vector similarity + keyword (SQLite FTS5 / BM25), fused with reciprocal rank fusion, permission-filtered."""
from __future__ import annotations

import re

import numpy as np

from .config import Settings
from .permissions import visible_doc_ids
from .store import Store

RRF_K = 60
MODES = ("hybrid", "vector", "keyword")


def rrf(rankings: list[list[int]], k: int = RRF_K, weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of ranked id lists. Higher is better. Ties keep first-list order."""
    weights = weights or [1.0] * len(rankings)
    score: dict[int, float] = {}
    for ranks, w in zip(rankings, weights):
        for pos, i in enumerate(ranks):
            score[i] = score.get(i, 0.0) + w / (k + pos + 1)
    return sorted(score.items(), key=lambda kv: -kv[1])


def fts_query(q: str) -> str | None:
    """Turn free text into a safe FTS5 query: quoted tokens joined by OR (so one missing word does not kill the search)."""
    toks = [t for t in re.findall(r"[\w.]+", q.lower()) if len(t) > 1]
    return " OR ".join('"' + t.replace('"', "") + '"' for t in toks) or None


def _best_per_doc(chunk_ids, doc_ids, scores, allowed: set[int]):
    """Rank documents by their best chunk. Returns [(doc_id, chunk_id, score)] best first."""
    best: dict[int, tuple[int, float]] = {}
    for c, d, sc in zip(chunk_ids, doc_ids, scores):
        d = int(d)
        if d in allowed and (d not in best or sc > best[d][1]):
            best[d] = (int(c), float(sc))
    return sorted(((d, c, sc) for d, (c, sc) in best.items()), key=lambda t: -t[2])


def vector_leg(store: Store, embedder, query: str, allowed: set[int]):
    cids, dids, m = store.matrix()
    if not len(cids) or not allowed:
        return []
    qv = embedder.embed_query(query)
    if m.shape[1] != qv.shape[0]:
        raise RuntimeError("index was built with a different embedding size; run a full rebuild")
    return _best_per_doc(cids, dids, m @ qv, allowed)


def keyword_leg(store: Store, query: str, allowed: set[int]):
    fq = fts_query(query)
    if not fq or not allowed:
        return []
    rows = store.db.execute(
        "SELECT fts.rowid AS cid, c.doc_id AS did, bm25(fts) AS sc FROM fts JOIN chunks c ON c.id = fts.rowid "
        "WHERE fts MATCH ? ORDER BY sc LIMIT 500", (fq,)).fetchall()
    return _best_per_doc([r["cid"] for r in rows], [r["did"] for r in rows], [-r["sc"] for r in rows], allowed)


def snippet(text: str, query: str, n: int = 40) -> str:
    words = text.split()
    if len(words) <= n:
        return text
    terms = {t for t in re.findall(r"\w+", query.lower()) if len(t) > 2}
    start = next((i for i, w in enumerate(words) if re.sub(r"\W", "", w.lower()) in terms), 0)
    start = max(0, min(start - 8, len(words) - n))
    return ("… " if start else "") + " ".join(words[start:start + n]) + (" …" if start + n < len(words) else "")


def search(store: Store, embedder, s: Settings, query: str, email: str | None = None, scope: str = "user",
           limit: int = 10, mode: str = "hybrid") -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    query = (query or "").strip()
    if not query:
        return []
    allowed = visible_doc_ids(store, email, scope, s.family_group, s.admin_sees_all)
    if not allowed:
        return []
    legs: dict[str, list] = {}
    if mode in ("hybrid", "vector"):
        legs["vector"] = vector_leg(store, embedder, query, allowed)
    if mode in ("hybrid", "keyword"):
        legs["keyword"] = keyword_leg(store, query, allowed)
    chunk_of = {name: {d: c for d, c, _ in leg} for name, leg in legs.items()}
    fused = rrf([[d for d, _, _ in leg] for leg in legs.values()])
    out = []
    for d, score in fused[:limit]:
        doc = store.get_doc(d)
        via = [n for n in legs if d in chunk_of[n]]
        cid = chunk_of["vector"][d] if "vector" in chunk_of and d in chunk_of["vector"] else chunk_of[via[0]][d]
        out.append({"doc_id": d, "title": doc["title"], "person": doc["person"], "treatment": doc["treatment"],
                    "record_type": doc["record_type"], "record_date": doc["record_date"], "link": doc["link"],
                    "snippet": snippet(store.chunk_text(cid), query), "score": round(score, 5), "matched_by": via})
    return out
