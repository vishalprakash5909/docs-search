"""Read-only Paperless-ngx client. Only GET requests are made (plus the token exchange). Never writes to Paperless.
The password comes from the environment (injected by vault/bin/with-secrets), is never logged or stored."""
from __future__ import annotations

import os
import time
from typing import Iterator

import requests


class Paperless:
    def __init__(self, base: str, user: str = "boot-admin", password: str | None = None, public_url: str = ""):
        self.base, self.user, self.public = base.rstrip("/"), user, public_url.rstrip("/")
        self._password = password
        self._tok = {"t": None, "at": 0.0}
        self._fields = None

    # --- plumbing
    def _token(self) -> str:
        if not self._tok["t"] or time.time() - self._tok["at"] > 3000:
            pw = self._password or os.environ.get("ADMIN_BOOT_PASSWORD")
            if not pw:
                raise RuntimeError("ADMIN_BOOT_PASSWORD not set (run through vault/bin/with-secrets apps/family-docs --)")
            r = requests.post(self.base + "/api/token/", json={"username": self.user, "password": pw}, timeout=30)
            r.raise_for_status()
            self._tok.update(t=r.json()["token"], at=time.time())
        return self._tok["t"]

    def _get(self, path: str, **params):
        r = requests.get(self.base + path, params=params or None, timeout=60,
                         headers={"Authorization": "Token " + self._token(), "Accept": "application/json; version=9"})
        r.raise_for_status()
        return r.json()

    def _pages(self, path: str, **params) -> Iterator[dict]:
        params.setdefault("page_size", 50)
        page = 1
        while True:
            d = self._get(path, page=page, **params)
            yield from d.get("results", [])
            if not d.get("next"):
                return
            page += 1

    # --- directory
    def directory(self) -> dict:
        users = [{"id": u["id"], "username": u["username"], "email": u.get("email"),
                  "is_superuser": u.get("is_superuser"), "groups": u.get("groups") or []} for u in self._pages("/api/users/")]
        groups = [{"id": g["id"], "name": g["name"]} for g in self._pages("/api/groups/")]
        return {"users": users, "groups": groups}

    def all_ids(self) -> set[int]:
        return {d["id"] for d in self._pages("/api/documents/", fields="id", page_size=500)}

    # --- documents
    def _field_defs(self) -> dict:
        if self._fields is None:
            defs = {}
            for f in self._pages("/api/custom_fields/"):
                opts = {}
                for i, o in enumerate((f.get("extra_data") or {}).get("select_options") or []):
                    opts[o["id"] if isinstance(o, dict) else i] = o["label"] if isinstance(o, dict) else o
                defs[f["id"]] = (f["name"], f.get("data_type"), opts)
            self._fields = defs
        return self._fields

    def _normalise(self, d: dict) -> dict:
        defs = self._field_defs()
        cf = {}
        for c in d.get("custom_fields") or []:
            name, kind, opts = defs.get(c["field"], (None, None, {}))
            v = c.get("value")
            if kind == "select" and v is not None:
                v = opts.get(v, v)
            if name and v not in (None, ""):
                cf[name] = str(v)
        perms = (d.get("permissions") or {}).get("view") or {}
        return {
            "id": d["id"], "title": d.get("title") or "", "content": d.get("content") or "",
            "notes": [n.get("note") for n in d.get("notes") or [] if n.get("note")],
            "person": cf.get("Person"), "treatment": cf.get("Treatment"), "record_type": cf.get("Record type"),
            "doctor": cf.get("Doctor / hospital"), "record_date": cf.get("Record date") or (d.get("created") or "")[:10] or None,
            "owner": d.get("owner"), "view_users": set(perms.get("users") or []), "view_groups": set(perms.get("groups") or []),
            "modified": d.get("modified"), "link": f"{self.public}/documents/{d['id']}/details" if self.public else f"/documents/{d['id']}",
        }

    def documents(self, modified_after: str | None = None) -> Iterator[dict]:
        params = {"ordering": "modified", "full_perms": "true"}
        if modified_after:
            params["modified__gt"] = modified_after
        for d in self._pages("/api/documents/", **params):
            yield self._normalise(d)
