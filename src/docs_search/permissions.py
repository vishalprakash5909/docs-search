"""Who may see which document in search results. Mirrors Paperless: owner, explicit view users/groups, unowned = everyone.

Superusers are NOT given a bypass (private records stay private) unless ADMIN_SEES_ALL is set.
scope="family": only what the whole family group may open (used for Vini's voice on the Mac, where nobody is signed in).
Anything unknown or missing fails closed: no email, or an email not in Paperless -> nothing."""
from __future__ import annotations

from .store import Store


def can_view(doc: dict, user: dict | None, family_gid: int | None, scope: str, admin_sees_all: bool = False) -> bool:
    if scope == "family":
        if doc["owner"] is None and not doc["view_users"] and not doc["view_groups"]:
            return True
        return family_gid is not None and family_gid in doc["view_groups"]
    if user is None:
        return False
    if admin_sees_all and user["is_superuser"]:
        return True
    if doc["owner"] is None and not doc["view_users"] and not doc["view_groups"]:
        return True
    return (doc["owner"] == user["id"] or user["id"] in doc["view_users"]
            or bool(user["groups"] & doc["view_groups"]))


def visible_doc_ids(store: Store, email: str | None, scope: str = "user", family_group: str = "family",
                    admin_sees_all: bool = False) -> set[int]:
    if scope not in ("user", "family"):
        raise ValueError("scope must be 'user' or 'family'")
    user = store.user_by_email(email) if scope == "user" else None
    if scope == "user" and user is None:
        return set()
    gid = store.group_id(family_group)
    return {d["id"] for d in store.all_docs() if can_view(d, user, gid, scope, admin_sees_all)}
