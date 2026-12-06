"""Build the prompt window under a fixed layout and token budget, and record why.

Budget arithmetic (``usable_context`` = 5000 in the default policy):

    available = usable_context - output_reserve - tool_reserve - request_overhead_reserve
                - tokens(fixed slices: guidelines, persona, tool surface, question)

The remainder is split between the dynamic slices by intent. Every slice is
filled greedily in priority order; a candidate tries ``full``, then ``summary``
(a persisted compression), then ``pointer``. Unused budget rolls forward in
``overflow_order``. A *required* row (the current version of any fact that a
seated row was built from) may only appear at full size - if it cannot fit the
assembler fails instead of silently dropping it.
"""

from __future__ import annotations

import html
import math
from copy import deepcopy
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

from .models import MemoryRow, dumps, digest, memory_id, ref
from .policy import BUDGET, FIXED_SLICES, MEMORY_INSTRUCTIONS, SLICE_ORDER, TIERS
from .selection import live, scope_matches, select
from .tokens import count_tokens, tokenizer_name

RENDERER_VERSION = "context-renderer-1"
SELECTION_VERSION = "context-selection-1"


class BudgetError(ValueError):
    """Raised when the window cannot be built without dropping required material."""


# -- rendering ---------------------------------------------------------------
def render(row: MemoryRow, tier: str = "full", compression: Optional[MemoryRow] = None) -> Optional[dict]:
    if tier == "summary":
        if compression is None:
            return None
        content = compression.content
    elif tier == "pointer":
        title = row.meta.get("title", row.id)
        content = f"Pointer: {title} ({memory_id(row)}). Call expand with this memory id to read the full text."
    else:
        content = row.content
    annotations = []
    for note, current in zip(row.meta.get("annotation_refs", []), row.meta.get("annotation_content", [])):
        text = "This memory used an earlier fact. Current canonical fact: " + current
        annotations.append(f'  <annotation current_fact_id="{memory_id(note["current"])}">{html.escape(text)}</annotation>')
    attrs = " ".join(f'{k}="{html.escape(v, quote=True)}"' for k, v in {"id": memory_id(row), "type": row.kind, "status": row.status}.items())
    text = f"<memory {attrs}>\n" + "\n".join(annotations + [f"  <content>{html.escape(content)}</content>"]) + "\n</memory>"
    return {
        "text": text,
        "id": memory_id(row),
        "ref": ref(row),
        "type": row.kind,
        "status": row.status,
        "tier": tier,
        "slice": row.slice,
        "tokens": count_tokens(text),
        "annotation_refs": row.meta.get("annotation_refs", []),
        "compression_ref": ref(compression) if compression else None,
    }


def tool_definitions(rows: Iterable[MemoryRow]) -> List[dict]:
    return [
        {"type": "function", "name": r.meta["name"], "description": r.content, "parameters": r.meta["inputSchema"], "strict": True}
        for r in sorted(rows, key=lambda r: r.id)
    ]


def check_compression(comp: MemoryRow, source: MemoryRow, scope: dict, at: datetime) -> None:
    """A persisted summary may only stand in for the exact bytes it summarised."""
    if (
        comp.kind != "compression"
        or not scope_matches(comp, scope)
        or not live(comp, at)
        or comp.meta.get("source_refs") != [ref(source)]
        or comp.meta.get("source_hash") != source.content_hash
    ):
        raise ValueError(f"Compression {ref(comp)} does not match source {ref(source)}")


# -- slice fitting -----------------------------------------------------------
def fit_slice(candidates: List[MemoryRow], budget: int, required: set, compressions: Dict[tuple, MemoryRow], scope: dict, at: datetime):
    """Greedy per-slice fit. Returns ``(seated, remaining_budget, excluded)``."""
    seated, excluded, remaining = [], [], budget
    for r in candidates:
        is_required = tuple(ref(r)) in required
        for tier in (("full",) if is_required else TIERS):
            comp = compressions.get(tuple(ref(r))) if tier == "summary" else None
            if comp is not None:
                check_compression(comp, r, scope, at)
            memory = render(r, tier, comp)
            if memory and memory["tokens"] <= remaining:
                seated.append(memory)
                remaining -= memory["tokens"]
                break
        else:
            if is_required:
                raise BudgetError(f"Required canonical fact {ref(r)} cannot fit at full size")
            excluded.append({"ref": ref(r), "rule": "slice_budget", "priority": r.meta["priority"]})
    return seated, remaining, excluded


# -- the assembler -------------------------------------------------------------
def assemble(
    rows: List[MemoryRow],
    scope: dict,
    *,
    intent: str = "fact_check",
    policy: dict | None = None,
    at: datetime | None = None,
    scn: int | None = None,
    model: str = "local-budget-only",
    compressions: Dict[tuple, MemoryRow] | None = None,
    tool_memories: Iterable[dict] = (),
    round_number: int = 0,
    required_refs: Iterable[list] = (),
    admit_current: bool = True,
) -> dict:
    at = at or datetime.now()
    policy = deepcopy(policy or BUDGET)
    shares = policy["shares"][intent]
    if abs(sum(shares.values()) - 1) > 1e-9 or any(v < 0 for v in shares.values()):
        raise BudgetError("Slice shares must be non-negative and sum to one")
    if round_number > policy["max_rounds"]:
        raise BudgetError("Tool round limit reached")

    candidates, excluded = select(rows, scope, policy, at)

    # Fixed slices must all be present.
    fixed = [r for r in candidates if r.slice in FIXED_SLICES]
    for s in FIXED_SLICES:
        if not any(r.slice == s for r in fixed):
            raise BudgetError(f"Required fixed slice missing: {s}")
    rules = "# Instructions\n" + "\n".join(r.content for r in fixed if r.slice in ("guidelines", "persona")) + "\n\n" + MEMORY_INSTRUCTIONS
    tools = tool_definitions(r for r in fixed if r.kind == "tool")
    question = next(r for r in fixed if r.slice == "question")
    fixed_cost = count_tokens(rules) + count_tokens(dumps(tools)) + count_tokens(question.content)
    available = policy["usable_context"] - policy["output_reserve"] - policy["tool_reserve"] - policy["request_overhead_reserve"] - fixed_cost
    if available < 0:
        raise BudgetError("Fixed slices exceed the available input budget")
    tool_memories = list(tool_memories)
    if sum(m["tokens"] for m in tool_memories) > min(policy["tool_reserve"], policy["max_tool_result_tokens"]):
        raise BudgetError("Cumulative tool results exceed the reserve")

    required = {tuple(r) for r in required_refs}
    if admit_current:
        required |= {tuple(a["current"]) for r in candidates for a in r.meta.get("annotation_refs", [])}
    compressions = compressions or {}

    seats, allocation, carry = [], {}, 0
    for slice_name in policy["overflow_order"]:
        share = math.floor(available * shares[slice_name])
        pool = [r for r in candidates if r.slice == slice_name]
        pool.sort(key=lambda r: (tuple(ref(r)) not in required, -r.meta["priority"], -r.valid_from.timestamp(), r.kind, r.id))
        seated, remaining, dropped = fit_slice(pool, share + carry, required, compressions, scope, at)
        seats += seated
        excluded += dropped
        allocation[slice_name] = {"base": share, "carry_in": carry, "used": share + carry - remaining}
        carry = remaining
    missing = required - {tuple(m["ref"]) for m in seats}
    if missing:
        raise BudgetError(f"Required source absent after selection: {sorted(missing)}")

    # Stable layout; the volatile tail is chronological, not by relevance.
    turn_index = {memory_id(r): r.meta.get("turn_index", 0) for r in candidates}
    seats.sort(key=lambda m: SLICE_ORDER.index(m["slice"]))
    tail = sorted((m for m in seats if m["slice"] == "volatile_tail"), key=lambda m: turn_index[m["id"]])
    seats = [m for m in seats if m["slice"] != "volatile_tail"] + tail + tool_memories

    material = "\n\n".join(m["text"] for m in seats)
    messages = [
        {"role": "developer", "content": rules},
        {"role": "user", "content": "# Memory context\n<memory_context>\n" + material + "\n</memory_context>\n\n# Current question\n" + question.content},
    ]
    request = {"model": model, "input": messages, "tools": tools, "max_output_tokens": policy["output_reserve"], "store": False}
    local_tokens = sum(count_tokens(m["content"]) for m in messages) + count_tokens(dumps(tools))
    if local_tokens + policy["output_reserve"] + policy["request_overhead_reserve"] > policy["usable_context"]:
        raise BudgetError("Final serialized text exceeds budget; stop rather than truncate")

    seated_refs = {tuple(m["ref"]) for m in seats}
    dependencies = {}
    for r in fixed + [r for r in candidates if tuple(ref(r)) in seated_refs]:
        for dep in [ref(r), *r.meta.get("source_refs", []), *[a["current"] for a in r.meta.get("annotation_refs", [])]]:
            dependencies[dumps(dep)] = dep
    for memory in tool_memories:
        for dep in memory.get("provenance", []):
            dependencies[dumps(dep)] = dep
    manifest = {
        "renderer_version": RENDERER_VERSION,
        "selection_version": SELECTION_VERSION,
        "tokenizer": tokenizer_name(),
        "evaluation_time": at.isoformat(),
        "scn": scn,
        "model": model,
        "scope": scope,
        "intent": intent,
        "round": round_number,
        "policy_hash": digest(dumps(policy)),
        "request_hash": digest(dumps(request)),
        "fixed_refs": [ref(r) for r in fixed],
        "required_refs": [list(r) for r in sorted(required)],
        "candidate_scores": [{"ref": ref(r), "rerank": r.rerank, "priority": r.meta["priority"]} for r in candidates],
        "dependencies": list(dependencies.values()),
        "tool_results": deepcopy(tool_memories),
        "available_dynamic_tokens": available,
        "local_text_tokens": local_tokens,
        "allocation": allocation,
        "excluded": excluded,
        "memories": [{k: v for k, v in m.items() if k != "text"} | {"position": i} for i, m in enumerate(seats)],
    }
    return {"request": request, "manifest": manifest, "memories": seats, "policy": policy}


class LoopBudget:
    """Cumulative reserve for tool results across rounds of one conversation turn."""

    def __init__(self, policy: dict = BUDGET) -> None:
        self.policy, self.rounds, self.tokens, self.memories = policy, 0, 0, []

    def add(self, row: MemoryRow) -> dict:
        memory = render(row)
        memory["slice"] = "tool_results"
        memory["provenance"] = deepcopy(row.meta.get("provenance", []))
        limit = min(self.policy["tool_reserve"], self.policy["max_tool_result_tokens"])
        if self.rounds + 1 > self.policy["max_rounds"] or self.tokens + memory["tokens"] > limit:
            raise BudgetError("Tool loop budget exhausted")
        self.rounds += 1
        self.tokens += memory["tokens"]
        self.memories.append(memory)
        return memory
