"""Benchmark: keyword vs vector vs hybrid top-3 hit rate on a corpus, with the real embedding model.
  .venv/bin/python bench/run.py                  # synthetic corpus (bench/corpus.py)
  .venv/bin/python bench/run.py --model /path    # compare another model (e.g. the general EmbeddingGemma)
Builds a throw-away in-memory index. Never touches Paperless or the real index."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus import DOCS, QUERIES  # noqa: E402
from docs_search.chunking import doc_chunks, fts_body, model_input  # noqa: E402
from docs_search.config import Settings  # noqa: E402
from docs_search.embedder import ModelEmbedder  # noqa: E402
from docs_search.search import search  # noqa: E402
from docs_search.store import Store  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=Settings().model_path)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    s = Settings(model_path=a.model, device=a.device, dtype="bfloat16")
    emb = ModelEmbedder(s.model_path, s.dtype, s.device, s.dim)
    st = Store(":memory:")
    st.set_directory([{"id": 1, "username": "t", "email": "t@x", "is_superuser": False, "groups": []}], [])
    t0 = time.time()
    for i, title, person, rtype, text in DOCS:
        doc = {"id": i, "title": title, "person": person, "record_type": rtype, "content": text, "notes": [], "owner": None,
               "view_users": set(), "view_groups": set(), "modified": "x", "link": f"/documents/{i}"}
        parts = doc_chunks(doc, s.chunk_words, s.chunk_overlap)
        st.upsert_doc(doc, parts, [fts_body(doc, c) for c in parts], emb.embed_docs([model_input(doc, c) for c in parts]))
    print(f"model: {a.model}  device={a.device}  docs={len(DOCS)}  queries={len(QUERIES)}  index build {time.time()-t0:.1f}s")
    hits = {m: 0 for m in ("keyword", "vector", "hybrid")}
    per_cat: dict[str, dict[str, list]] = {}
    rows = []
    for q, cat, rel in QUERIES:
        row = {"q": q, "cat": cat}
        for m in hits:
            top = [r["doc_id"] for r in search(st, emb, s, q, "t@x", limit=3, mode=m)]
            ok = bool(set(top) & rel)
            hits[m] += ok
            row[m] = ok
            per_cat.setdefault(cat, {}).setdefault(m, []).append(ok)
        rows.append(row)
    n = len(QUERIES)
    print(f"\nTop-3 hit rate over {n} queries:")
    for m, h in hits.items():
        print(f"  {m:8s} {h}/{n} = {100*h/n:.0f}%")
    print("\nQueries where hybrid missed or keyword/vector disagreed:")
    for r in rows:
        if not r["hybrid"] or r["keyword"] != r["vector"]:
            print(f"  {r['q']!r:42} [{r['cat']}] keyword={r['keyword']} vector={r['vector']} hybrid={r['hybrid']}")
    t = time.time(); search(st, emb, s, "thyroid", "t@x"); print(f"\none hybrid query (model warm): {1000*(time.time()-t):.0f} ms")


if __name__ == "__main__":
    main()
