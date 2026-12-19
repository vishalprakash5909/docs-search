import itertools
import pytest

from docs_search.config import Settings
from docs_search.embedder import FakeEmbedder
from docs_search.store import Store


class FakePaperless:
    """In-memory stand-in for the read-only Paperless client."""
    def __init__(self):
        self.docs, self.users, self.groups, self._t = {}, [], [], itertools.count(1)
        self.calls = 0

    def put(self, id, title, content="", **kw):
        d = {"id": id, "title": title, "content": content, "notes": [], "person": None, "treatment": None, "record_type": None,
             "doctor": None, "record_date": None, "owner": None, "view_users": set(), "view_groups": set(),
             "modified": f"2026-12-19T10:{next(self._t):02d}:00Z", "link": f"/documents/{id}"}
        d.update(kw); self.docs[id] = d
        return d

    def directory(self): return {"users": self.users, "groups": self.groups}
    def all_ids(self): return set(self.docs)

    def documents(self, modified_after=None):
        self.calls += 1
        for d in sorted(self.docs.values(), key=lambda x: x["modified"]):
            if not modified_after or d["modified"] > modified_after:
                yield dict(d)


@pytest.fixture
def settings(tmp_path):
    return Settings(index_path=str(tmp_path / "i.sqlite"), heartbeat_path=str(tmp_path / "hb.json"), alert_cli="/nonexistent",
                    min_free_mb=0, dim=768, dtype="float32")


@pytest.fixture
def store(): return Store(":memory:")
@pytest.fixture
def emb(): return FakeEmbedder(dim=64, synonyms={"thyroid": "tsh", "sugar": "hba1c", "cholesterol": "ldl"})


@pytest.fixture
def pl():
    p = FakePaperless()
    p.groups = [{"id": 1, "name": "family"}]
    p.users = [{"id": 2, "username": "admin", "email": "root@localhost", "is_superuser": True, "groups": []},
               {"id": 3, "username": "vi", "email": "Vi@example.com", "is_superuser": False, "groups": [1]},
               {"id": 4, "username": "ni", "email": "ni@example.com", "is_superuser": False, "groups": [1]},
               {"id": 5, "username": "guest", "email": "guest@example.com", "is_superuser": False, "groups": []}]
    return p
