"""Demonstrate the tool surface and the cumulative tool-result budget.

Round 0 assembles a window under a tight budget so some rows appear as
pointers. The agent then calls ``lookup_entity`` (current fact + labelled
history), ``expand`` (only valid for a pointer issued in this window) and
``search_memory``. Each result becomes a ``tool_results`` memory, and the
window is re-assembled with those memories appended - until the loop budget
says stop.

    python examples/run_tool_loop.py
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from context_assembler import BUDGET, BudgetError, assemble  # noqa: E402
from context_assembler.manifest import explain  # noqa: E402
from context_assembler.retrieval import rerank  # noqa: E402
from context_assembler.tools import MemoryManager  # noqa: E402
from examples.fact_check_corpus import AS_OF, QUESTION, SCOPE, build_store  # noqa: E402


def main() -> int:
    store = build_store()
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 3300  # tight on purpose: forces summary/pointer tiers
    rows = rerank(QUESTION, store.rows())
    manager = MemoryManager(store, SCOPE, at=AS_OF, policy=policy)

    result = assemble(rows, SCOPE, intent="fact_check", policy=policy, at=AS_OF, scn=store.scn)
    manager.register_pointers(result)
    print("round 0:")
    print(explain(result["manifest"]))
    pointers = [m for m in result["manifest"]["memories"] if m["tier"] == "pointer"]
    print(f"\npointers issued: {[p['id'] for p in pointers]}")

    # Tool round 1: canonical lookup with labelled history.
    out = manager.lookup_entity("model:helios-rag", "beir_ndcg10")
    print("\nlookup_entity ->", out["current"], "| history:", [(h["ref"][2], h["lifecycle"]) for h in out["history"]])

    # Tool round 2: expand one pointer (if any were issued).
    if pointers:
        out = manager.expand(pointers[0]["id"])
        print("expand ->", out["ref"])
    try:
        manager.expand("Bnotissued00")
    except KeyError as exc:
        print("expand(unissued) ->", exc)

    # Tool round 3: bounded search.
    out = manager.search_memory("Atlas-Retriever BEIR September")
    print("search_memory ->", [h["ref"][1] for h in out["hits"]])

    # Re-assemble with the tool results appended under the reserve.
    result = assemble(rows, SCOPE, intent="fact_check", policy=policy, at=AS_OF, scn=store.scn, tool_memories=manager.loop.memories, round_number=manager.loop.rounds)
    print(f"\nround {manager.loop.rounds}: {len(result['memories'])} memories, tool-result tokens={manager.loop.tokens}")
    print("tool_results slice:", [m["ref"][1] for m in result["manifest"]["memories"] if m["slice"] == "tool_results"])

    # A fourth round exceeds max_rounds.
    try:
        manager.search_memory("anything else")
    except BudgetError as exc:
        print("round 4 ->", exc)
    print("clarify ->", manager.clarify("Which retrieval workload do you mean: BEIR or the internal split?"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
