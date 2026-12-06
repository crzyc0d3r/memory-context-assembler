"""Context assembler: turn retrieved memory into a budgeted, auditable prompt window.

The pipeline is:

    MemoryStore (versioned rows, validity windows, soft deletes, SCN snapshots)
        -> retrieval.rerank (lexical relevance score in [0, 1])
        -> selection.select (scope, lifecycle, precedence, annotations, dedup)
        -> assembly.assemble (slice budgets, degradation tiers, rendering, manifest)
        -> manifest.replay (rebuild the same request from a recorded snapshot)
"""

from .models import MemoryRow, ref, memory_id
from .policy import BUDGET, SLICE_ORDER
from .store import MemoryStore
from .selection import select
from .assembly import assemble, BudgetError
from .manifest import save_manifest, replay

__all__ = [
    "MemoryRow",
    "ref",
    "memory_id",
    "BUDGET",
    "SLICE_ORDER",
    "MemoryStore",
    "select",
    "assemble",
    "BudgetError",
    "save_manifest",
    "replay",
]
