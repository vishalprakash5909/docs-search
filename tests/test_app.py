from fastapi.testclient import TestClient

from docs_search.app import create_app
from conftest import FakePaperless


def make(settings, store, emb, pl, key=""):
    settings.api_key = key
    return create_app(settings, store, emb, pl, background=False)


def test_health_sync_search_flow(settings, store, emb, pl):
    pl.put(1, "TSH report", "thyroid TSH 2.1", owner=3, view_groups={1})
    app = make(settings, store, emb, pl)
    c = TestClient(app, client=("127.0.0.1", 5000))
    assert c.post("/sync").json()["added"] == 1
    r = c.get("/search", params={"q": "thyroid", "email": "vi@example.com"}).json()
    assert r["count"] == 1 and "not medical advice" in r["disclaimer"]
    assert c.get("/search", params={"q": "thyroid", "email": "guest@example.com"}).json()["count"] == 0
    assert c.get("/health").json()["documents"] == 1


def test_bad_params_and_local_only_and_key(settings, store, emb, pl):
    c = TestClient(make(settings, store, emb, pl, key="k"), client=("127.0.0.1", 1))
    assert c.get("/search", params={"q": "x"}).status_code == 401
    assert c.get("/search", params={"q": "x"}, headers={"x-search-key": "k"}).status_code == 200
    assert c.get("/search", params={"q": "x", "mode": "bad"}, headers={"x-search-key": "k"}).status_code == 400
    remote = TestClient(make(settings, store, emb, pl), client=("10.0.0.5", 1))
    assert remote.get("/search", params={"q": "x"}).status_code == 403
