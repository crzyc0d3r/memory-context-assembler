"""Memory row model and stable identifiers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Optional

# Kinds that the assembler knows how to place. Each kind maps to a default slice.
KINDS = {
    "guideline": "guidelines",
    "persona": "persona",
    "tool": "tools",
    "entity": "durable_facts",
    "workflow": "durable_facts",
    "kb": "evidence",
    "summary": "recalled_history",
    "conversation": "volatile_tail",
    "compression": "recalled_history",
    "question": "question",
}

# How a row is labelled inside the window. A status describes the row's role,
# not whether its claim is correct.
STATUS = {
    "entity": "current",
    "workflow": "current",
    "summary": "historical",
    "conversation": "unverified",
    "compression": "derived",
}


def dumps(value: Any) -> str:
    """Canonical JSON used for hashing (sorted keys, compact, ISO datetimes)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=lambda x: x.isoformat() if isinstance(x, datetime) else str(x),
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(text.split())


@dataclass
class MemoryRow:
    """One versioned record from one of the typed memory tables.

    ``valid_from`` / ``valid_until`` give the validity window, ``deleted_at`` is a
    soft delete, and a correction is a *new version* of the same ``id`` (the old
    version keeps its bytes so history can be explained later).
    """

    kind: str
    id: str
    content: str
    tenant_id: str = "acme"
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    thread_id: Optional[str] = None
    version: int = 1
    valid_from: datetime = field(default_factory=lambda: datetime(2026, 7, 1))
    valid_until: Optional[datetime] = None
    deleted_at: Optional[datetime] = None
    confidence: float = 1.0
    rerank: float = 0.0
    slice: Optional[str] = None
    claim_key: Optional[str] = None
    meta: dict = field(default_factory=dict)
    content_hash: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Unknown memory kind: {self.kind}")
        if self.slice is None:
            self.slice = KINDS[self.kind]
        if self.content_hash is None:
            self.content_hash = digest(normalize_text(self.content))

    # -- helpers -----------------------------------------------------------
    @property
    def status(self) -> str:
        return STATUS.get(self.kind, "evidence")

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self, **changes: Any) -> "MemoryRow":
        data = self.to_dict()
        data.update(changes)
        if "content" in changes and "content_hash" not in changes:
            data["content_hash"] = None
        data["meta"] = json.loads(json.dumps(data["meta"], default=str))
        return MemoryRow(**data)


def ref(row: MemoryRow) -> list:
    """Stable reference: (table kind, row id, version)."""
    return [row.kind, row.id, row.version]


def memory_id(row_or_ref) -> str:
    """Short opaque id shown to the model (``B`` + 10 hex chars of the ref hash)."""
    r = row_or_ref if isinstance(row_or_ref, (list, tuple)) else ref(row_or_ref)
    return "B" + digest(dumps(list(r)))[:10]
