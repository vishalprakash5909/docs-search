import pytest

from docs_search import memory
from docs_search.chunking import chunk_text, doc_chunks, header, model_input
from docs_search.config import Settings
from docs_search.embedder import FakeEmbedder, ModelEmbedder
from docs_search.permissions import visible_doc_ids
from docs_search.search import fts_query, rrf, search, snippet
from docs_search.sync import LowMemory, sync


# ---- chunking
def test_chunk_short_text_is_one_chunk():
    assert chunk_text("a b c", 10, 2) == ["a b c"]

def test_chunk_empty():
    assert chunk_text("", 10, 2) == [] and chunk_text("   \n ", 10, 2) == []

def test_chunk_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    ch = chunk_text(" ".join(words), 40, 10)
    assert [len(c.split()) for c in ch] == [40, 40, 40]
    assert ch[0].split()[-10:] == ch[1].split()[:10]          # overlap
    assert ch[-1].split()[-1] == "w99"                        # nothing lost at the end
    assert set(" ".join(ch).split()) == set(words)

def test_chunk_exact_boundary_no_empty_tail():
    ch = chunk_text(" ".join(str(i) for i in range(40)), 40, 10)
    assert len(ch) == 1

def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError): chunk_text("a b", 5, 5)

def test_header_and_model_input_prefix():
    d = {"title": "TSH report", "person": "Asha", "record_type": "Lab", "record_date": "2026-01-02"}
    assert header(d) == "TSH report. Person: Asha. Type: Lab. Date: 2026-01-02."
    assert model_input(d, "TSH 2.1").startswith("title: TSH report | text: TSH report. Person: Asha")

def test_summary_note_becomes_own_chunk_and_empty_doc_still_indexed():
    assert len(doc_chunks({"content": "x y", "notes": ["plain words"]})) == 2
    assert doc_chunks({"content": "", "notes": []}) == [""]


# ---- fusion
def test_rrf_prefers_docs_in_both_lists():
    fused = [d for d, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[:2] == [1, 3] and set(fused) == {1, 2, 3, 4}

def test_rrf_single_list_keeps_order_and_weights():
    assert [d for d, _ in rrf([[5, 6, 7]])] == [5, 6, 7]
    assert rrf([[1], [2]], weights=[1, 3])[0][0] == 2

def test_fts_query_is_safe():
    assert fts_query('thyroid "test" OR; DROP') == '"thyroid" OR "test" OR "or" OR "drop"'
    assert fts_query("?? !") is None

def test_snippet_centres_on_match():
    text = " ".join(f"w{i}" for i in range(100)) + " thyroid " + " ".join(f"z{i}" for i in range(100))
    assert "thyroid" in snippet(text, "thyroid")


# ---- sync
def build(store, pl, emb, settings, **kw):
    return sync(store, pl, emb, settings, mem_probe=lambda: 10**6, **kw)

def test_sync_adds_then_is_incremental(store, pl, emb, settings):
    pl.put(1, "TSH report", "TSH 2.1 thyroid", person="Asha")
    pl.put(2, "Car insurance", "policy renewal")
    r = build(store, pl, emb, settings)
    assert (r["added"], r["updated"], r["deleted"], r["documents"]) == (2, 0, 0, 2)
    n = emb.calls
    r = build(store, pl, emb, settings)
    assert r["added"] == r["updated"] == 0 and emb.calls == n    # nothing re-embedded
    pl.put(2, "Car insurance", "policy renewal 2027")
    r = build(store, pl, emb, settings)
    assert (r["added"], r["updated"]) == (0, 1) and emb.calls > n

def test_sync_removes_deleted_documents(store, pl, emb, settings):
    pl.put(1, "A", "alpha"); pl.put(2, "B", "beta"); build(store, pl, emb, settings)
    del pl.docs[1]
    r = build(store, pl, emb, settings)
    assert r["deleted"] == 1 and store.doc_ids() == {2}
    assert store.counts()["chunks"] == 1
    assert store.db.execute("SELECT COUNT(*) FROM fts").fetchone()[0] == 1   # keyword index cleaned too

def test_full_rebuild_reembeds_everything(store, pl, emb, settings):
    pl.put(1, "A", "alpha"); build(store, pl, emb, settings); n = emb.calls
    build(store, pl, emb, settings, full=True)
    assert emb.calls > n and store.counts()["documents"] == 1

def test_low_memory_guard_refuses_to_start(store, pl, emb, settings):
    settings.min_free_mb = 2000
    with pytest.raises(LowMemory):
        sync(store, pl, emb, settings, mem_probe=lambda: 500)
    assert emb.calls == 0
    assert memory.enough(1000, lambda: 1000) and not memory.enough(1001, lambda: 1000)

def test_sync_is_read_only_toward_paperless():
    import inspect, docs_search.paperless as p
    src = inspect.getsource(p)
    assert "requests.get" in src and "requests.put" not in src and "requests.patch" not in src and "requests.delete" not in src
    assert src.count("requests.post") == 1                    # token exchange only


# ---- search + permissions
def seeded(store, pl, emb, settings):
    pl.put(1, "TSH report", "TSH 2.1 mIU/L thyroid stimulating hormone normal", person="Asha", owner=3, view_groups={1})   # family-shared
    pl.put(2, "Private HbA1c", "HbA1c 6.9 percent diabetes sugar", person="Vi", owner=3)                                 # private to Vi
    pl.put(3, "Lipid profile", "LDL cholesterol 130 HDL 45", person="Ni", owner=4, view_groups={1})
    pl.put(4, "Car insurance", "policy number renewal premium vehicle")                                                    # unowned
    pl.put(5, "Shared with guest only", "thyroid antibody test", owner=4, view_users={5})
    build(store, pl, emb, settings)

def ids(res): return [r["doc_id"] for r in res]

def test_search_vector_synonym_and_keyword_agree(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    r = search(store, emb, settings, "thyroid", "vi@example.com")        # emails are case-insensitive
    assert ids(r)[0] == 1 and set(r[0]["matched_by"]) == {"vector", "keyword"}
    assert ids(search(store, emb, settings, "cholesterol", "ni@example.com"))[0] == 3

def test_private_document_hidden_from_other_family_member(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    assert 2 in ids(search(store, emb, settings, "HbA1c sugar", "vi@example.com"))
    assert 2 not in ids(search(store, emb, settings, "HbA1c sugar", "ni@example.com"))
    assert 2 not in ids(search(store, emb, settings, "HbA1c sugar", None, scope="family"))

def test_superuser_has_no_bypass_unless_enabled(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    assert 2 not in visible_doc_ids(store, "root@localhost")
    assert 2 in visible_doc_ids(store, "root@localhost", admin_sees_all=True)

def test_unknown_or_missing_email_fails_closed(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    assert search(store, emb, settings, "thyroid", None) == []
    assert search(store, emb, settings, "thyroid", "nobody@example.com") == []
    assert search(store, emb, settings, "thyroid", "") == []

def test_explicit_view_user_and_group_rules(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    assert visible_doc_ids(store, "guest@example.com") == {4, 5}            # unowned + shared with them, not family docs
    assert visible_doc_ids(store, "ni@example.com") == {1, 3, 4, 5}         # family group + own; not Vi's private doc
    assert visible_doc_ids(store, None, scope="family") == {1, 3, 4}        # voice on the Mac: family-shared + unowned only

def test_modes_and_limit_and_empty_query(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    assert all(r["matched_by"] == ["keyword"] for r in search(store, emb, settings, "insurance", "vi@example.com", mode="keyword"))
    assert all(r["matched_by"] == ["vector"] for r in search(store, emb, settings, "insurance", "vi@example.com", mode="vector"))
    assert len(search(store, emb, settings, "report", "vi@example.com", limit=1)) <= 1
    assert search(store, emb, settings, "   ", "vi@example.com") == []
    with pytest.raises(ValueError): search(store, emb, settings, "x", "vi@example.com", mode="nope")

def test_deleted_doc_no_longer_found(store, pl, emb, settings):
    seeded(store, pl, emb, settings); del pl.docs[3]; build(store, pl, emb, settings)
    assert 3 not in ids(search(store, emb, settings, "cholesterol", "ni@example.com"))

def test_result_has_link_title_snippet(store, pl, emb, settings):
    seeded(store, pl, emb, settings)
    r = search(store, emb, settings, "thyroid", "vi@example.com")[0]
    assert r["link"] == "/documents/1" and r["title"] == "TSH report" and "TSH" in r["snippet"] and r["person"] == "Asha"


# ---- model wrapper lifecycle and settings
def test_idle_unload_after_five_minutes_without_loading_a_model():
    t = [0.0]
    e = ModelEmbedder("/nonexistent", idle_s=300, clock=lambda: t[0])
    e._model, e._last = object(), 0.0                     # pretend loaded at t=0
    t[0] = 299; assert not e.unload_if_idle() and e.loaded
    t[0] = 301; assert e.unload_if_idle() and not e.loaded
    assert not e.unload_if_idle()                          # nothing left to unload

def test_float16_is_refused():
    with pytest.raises(ValueError): ModelEmbedder("/x", dtype="float16")
    with pytest.raises(ValueError): Settings(dtype="float16")
    with pytest.raises(ValueError): Settings(dim=100)

def test_matryoshka_cut_is_renormalised():
    import numpy as np
    from docs_search.embedder import _norm
    v = _norm(np.random.rand(3, 768), 256)
    assert v.shape == (3, 256) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


# ---- Paperless payload mapping (shape of the Paperless-ngx REST API with full_perms=true)
def test_paperless_payload_is_normalised():
    from docs_search.paperless import Paperless
    p = Paperless("http://x", public_url="https://docs.example")
    p._fields = {1: ("Person", "string", {}), 2: ("Record type", "select", {0: "Lab", 1: "Scan"}), 4: ("Record date", "date", {}),
                 5: ("Treatment", "string", {})}
    d = p._normalise({"id": 9, "title": "TSH", "content": "TSH 2", "created": "2026-01-05T00:00:00Z", "modified": "2026-12-19T10:00:00Z",
                      "owner": 3, "notes": [{"note": "Plain summary"}],
                      "custom_fields": [{"field": 1, "value": "Asha"}, {"field": 2, "value": 1}, {"field": 5, "value": ""}],
                      "permissions": {"view": {"users": [4], "groups": [1]}, "change": {"users": [], "groups": []}}})
    assert d["person"] == "Asha" and d["record_type"] == "Scan" and d["treatment"] is None
    assert d["record_date"] == "2026-01-05" and d["owner"] == 3 and d["view_users"] == {4} and d["view_groups"] == {1}
    assert d["notes"] == ["Plain summary"] and d["link"] == "https://docs.example/documents/9/details"
