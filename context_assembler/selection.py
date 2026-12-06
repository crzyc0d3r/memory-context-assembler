"""Decide *what belongs* in the window before anything is rendered.

Rules, applied in order, each recorded with a rule name when it excludes a row:

1. ``scope``            - rows for another tenant / user / agent / thread are dropped
                          silently (the database's row-level security would never
                          return them, so they are not reported as exclusions).
2. ``lifecycle``        - deleted, superseded, expired, or not-yet-valid rows.
3. ``scope_precedence`` - for one claim key, the narrowest scope wins, then the
                          newest validity, then the highest version.
4. annotations          - a surviving row whose ``meta.source_refs`` point at a
                          superseded claim gets an annotation naming the current fact.
5. ``exact_text_duplicate`` - identical normalised text (same claim identity) is
                          kept once, in the most authoritative copy.
"""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import datetime
from typing import Dict, List, Tuple

from .models import MemoryRow, ref
from .policy import AUTHORITY, BUDGET, SLICE_ORDER


def scope_matches(row: MemoryRow, scope: dict) -> bool:
    if row.tenant_id != scope["tenant_id"]:
        return False
    return all(getattr(row, k) is None or getattr(row, k) == scope[k] for k in ("user_id", "agent_id", "thread_id"))


def live(row: MemoryRow, at: datetime) -> bool:
    return row.deleted_at is None and row.valid_from <= at and (row.valid_until is None or row.valid_until > at)


def lifecycle(row: MemoryRow, at: datetime) -> str:
    """Name the reason a row is not live (for explanations)."""
    if row.deleted_at is not None:
        return "deleted"
    if row.valid_from > at:
        return "not_yet_valid"
    if row.valid_until is not None and row.valid_until <= at:
        return "superseded_or_expired"
    return "live"


def scope_rank(row: MemoryRow) -> Tuple[int, int, int]:
    """Narrower scope outranks wider: thread > user > agent > tenant-wide."""
    return tuple(int(getattr(row, k) is not None) for k in ("thread_id", "user_id", "agent_id"))


def priority(row: MemoryRow, policy: dict, at: datetime) -> float:
    for number in (row.rerank, row.confidence):
        if number is None or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f"Scores must lie in [0, 1]; got {number!r} on {ref(row)}")
    age_days = max(0.0, (at - row.valid_from).total_seconds() / 86400)
    w = policy["weights"]
    return w["rerank"] * row.rerank + w["confidence"] * row.confidence + w["recency"] * math.exp(-age_days / policy["recency_days"])


def select(rows: List[MemoryRow], scope: dict, policy: dict = BUDGET, at: datetime | None = None):
    """Return ``(candidates, exclusions)``.

    ``candidates`` carry ``priority``, ``annotation_refs`` and ``annotation_content``
    in ``row.meta`` and are ordered by slice, then priority.
    """
    at = at or datetime.now()
    scoped = [deepcopy(r) for r in rows if scope_matches(r, scope)]
    exclusions: List[dict] = []
    candidates: List[MemoryRow] = []
    for r in scoped:
        if not live(r, at):
            exclusions.append({"ref": ref(r), "rule": "lifecycle", "detail": lifecycle(r, at)})
            continue
        r.meta["priority"] = round(priority(r, policy, at), 6)
        r.meta["annotation_refs"] = []
        r.meta["annotation_content"] = []
        candidates.append(r)

    # Resolve canonical claims (entity / workflow rows with a claim key).
    claims: Dict[str, Tuple[tuple, MemoryRow]] = {}
    for r in candidates:
        if r.kind in ("entity", "workflow") and r.claim_key:
            order = (scope_rank(r), r.valid_from, r.version, r.id)
            if r.claim_key not in claims or order > claims[r.claim_key][0]:
                claims[r.claim_key] = (order, r)
    kept: List[MemoryRow] = []
    for r in candidates:
        if r.kind in ("entity", "workflow") and r.claim_key in claims and ref(r) != ref(claims[r.claim_key][1]):
            exclusions.append({"ref": ref(r), "rule": "scope_precedence"})
        else:
            kept.append(r)

    # Annotate rows that were built from a now-superseded claim.
    by_ref = {tuple(ref(r)): r for r in scoped}
    for r in kept:
        for old_ref in r.meta.get("source_refs", []):
            old = by_ref.get(tuple(old_ref))
            replacement = claims.get(old.claim_key) if old and old.claim_key else None
            if replacement and ref(replacement[1]) != list(old_ref):
                r.meta["annotation_refs"].append({"source": list(old_ref), "current": ref(replacement[1])})
                r.meta["annotation_content"].append(replacement[1].content)

    # Exact-text dedup: most authoritative copy first.
    kept.sort(key=lambda r: (AUTHORITY.get(r.kind, 9), tuple(-n for n in scope_rank(r)), -r.meta["priority"], r.kind, r.id))
    seen, deduped = set(), []
    for r in kept:
        key = (r.content_hash, r.claim_key)
        duplicate = key in seen or (
            r.kind == "conversation" and any(x.content_hash == r.content_hash for x in deduped)
        )
        if duplicate:
            exclusions.append({"ref": ref(r), "rule": "exact_text_duplicate"})
        else:
            seen.add(key)
            deduped.append(r)

    deduped.sort(key=lambda r: (SLICE_ORDER.index(r.slice), -r.meta["priority"], -r.valid_from.timestamp(), r.kind, r.id))
    return deduped, exclusions
