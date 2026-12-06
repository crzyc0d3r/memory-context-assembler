"""An in-memory, versioned memory store with point-in-time snapshots.

This stands in for the typed memory tables of a real database. Three ideas
from that design are kept:

* **Versions, not overwrites.** ``correct()`` closes the old version's validity
  window and inserts a new version of the same row. The old bytes stay so a
  historical summary can still be explained.
* **Soft deletes.** ``delete()`` stamps ``deleted_at``; the row is excluded by
  lifecycle rules but remains available for replay.
* **System change numbers.** Every ``commit()`` bumps an integer SCN and keeps a
  snapshot, so ``rows_at(scn)`` behaves like a flashback query and lets a
  recorded manifest be rebuilt from the exact rows the model saw.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

from .models import MemoryRow, ref


class MemoryStore:
    def __init__(self) -> None:
        self._rows: Dict[Tuple[str, str, int], MemoryRow] = {}
        self._snapshots: Dict[int, Dict[Tuple[str, str, int], MemoryRow]] = {}
        self.scn = 0

    # -- writes --------------------------------------------------------------
    def add(self, *rows: MemoryRow) -> None:
        for row in rows:
            key = tuple(ref(row))
            if key in self._rows:
                raise ValueError(f"Row already exists: {key}")
            self._rows[key] = row

    def correct(self, kind: str, row_id: str, new_content: str, at: datetime, **changes) -> MemoryRow:
        """Supersede the latest version of a row with a corrected version."""
        current = self.latest(kind, row_id)
        if current is None:
            raise KeyError((kind, row_id))
        if current.valid_until is None or current.valid_until > at:
            current.valid_until = at
        new = current.copy(content=new_content, version=current.version + 1, valid_from=at, valid_until=None, **changes)
        new.meta = dict(new.meta, supersedes=ref(current))
        self.add(new)
        return new

    def delete(self, kind: str, row_id: str, at: datetime, version: Optional[int] = None) -> None:
        row = self.get(kind, row_id, version) if version else self.latest(kind, row_id)
        if row is None:
            raise KeyError((kind, row_id, version))
        row.deleted_at = at

    def commit(self) -> int:
        """Freeze the current state under a new SCN and return it."""
        self.scn += 1
        self._snapshots[self.scn] = deepcopy(self._rows)
        return self.scn

    # -- reads ---------------------------------------------------------------
    def get(self, kind: str, row_id: str, version: int) -> Optional[MemoryRow]:
        return self._rows.get((kind, row_id, version))

    def latest(self, kind: str, row_id: str) -> Optional[MemoryRow]:
        versions = [r for (k, i, _v), r in self._rows.items() if k == kind and i == row_id]
        return max(versions, key=lambda r: r.version) if versions else None

    def rows(self) -> List[MemoryRow]:
        return list(self._rows.values())

    def rows_at(self, scn: int) -> List[MemoryRow]:
        """Rows exactly as they were when ``scn`` was committed (flashback read)."""
        if scn not in self._snapshots:
            raise KeyError(f"No snapshot for SCN {scn}; retention may have expired")
        return [deepcopy(r) for r in self._snapshots[scn].values()]

    def history(self, kind: str, row_id: str) -> List[MemoryRow]:
        return sorted(
            (r for (k, i, _v), r in self._rows.items() if k == kind and i == row_id),
            key=lambda r: r.version,
        )

    def by_claim(self, claim_key: str) -> List[MemoryRow]:
        return sorted((r for r in self._rows.values() if r.claim_key == claim_key), key=lambda r: r.version)

    def extend(self, rows: Iterable[MemoryRow]) -> None:
        self.add(*rows)
