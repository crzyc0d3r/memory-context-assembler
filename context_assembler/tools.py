"""The four tools an agent can call against the memory manager.

Each tool maps to one method on :class:`MemoryManager`. Tenant identity comes
from the manager (verified auth claims in production), never from tool
arguments. Results are turned into tool-result memories that occupy the
``tool_results`` slice under the cumulative :class:`LoopBudget`.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Dict, List, Optional

from .assembly import LoopBudget
from .models import MemoryRow, memory_id, ref
from .retrieval import search
from .selection import lifecycle, live, scope_matches, select
from .store import MemoryStore


def tool_rows(agent_id: str = "agent:research_v1") -> List[MemoryRow]:
    """Tool definitions live in memory too, so the surface can be versioned per scope."""

    def schema(props: dict) -> dict:
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    specs = [
        ("search_memory", "Search accessible memory.", schema({"query": {"type": "string", "minLength": 1, "maxLength": 500}})),
        (
            "lookup_entity",
            "Read the current canonical fact and labelled history for a named entity.",
            schema({"subject": {"type": "string", "description": "Canonical entity name, e.g. model:helios-rag"}, "predicate": {"type": "string", "description": "Canonical field key, e.g. beir_ndcg10"}}),
        ),
        ("expand", "Expand a pointer issued in the current window.", schema({"memory_id": {"type": "string"}})),
        ("clarify", "Ask the user a short clarifying question.", schema({"question": {"type": "string", "maxLength": 300}})),
    ]
    return [MemoryRow("tool", f"tool_{name}", desc, agent_id=agent_id, meta={"name": name, "inputSchema": sch}) for name, desc, sch in specs]


class MemoryManager:
    def __init__(self, store: MemoryStore, scope: dict, at: Optional[datetime] = None, policy: Optional[dict] = None) -> None:
        self.store, self.scope, self.at = store, scope, at or datetime.now()
        self.loop = LoopBudget(policy) if policy else LoopBudget()
        self.issued_pointers: Dict[str, MemoryRow] = {}

    # -- helpers -----------------------------------------------------------------
    def _visible(self) -> List[MemoryRow]:
        return [r for r in self.store.rows() if scope_matches(r, self.scope) and live(r, self.at)]

    def active_toolbox(self) -> List[MemoryRow]:
        return [r for r in self._visible() if r.kind == "tool"]

    def register_pointers(self, result: dict) -> None:
        """Remember which pointer-tier memories this window issued (expand is only valid for those)."""
        by_id = {memory_id(r): r for r in self._visible()}
        self.issued_pointers = {}
        for m in result["memories"]:
            row = by_id.get(m["id"])
            if m["tier"] == "pointer" and row is not None and m["ref"] == ref(row):
                self.issued_pointers[m["id"]] = deepcopy(row)

    def _result_row(self, name: str, content: str, provenance: list) -> MemoryRow:
        row = MemoryRow("kb", f"toolresult_{name}_{self.loop.rounds + 1}", content, meta={"title": f"{name} result", "provenance": provenance}, **{k: self.scope[k] for k in ("tenant_id", "user_id", "agent_id", "thread_id")})
        row.slice = "tool_results"
        return row

    # -- the tools -----------------------------------------------------------------
    def search_memory(self, query: str) -> dict:
        hits = search(query, self._visible(), limit=5)
        text = "\n".join(f"[{memory_id(h)}] ({h.kind}/{h.status}) {h.content}" for h in hits) or "No matching memory."
        memory = self.loop.add(self._result_row("search_memory", text, [ref(h) for h in hits]))
        return {"hits": [{"id": memory_id(h), "ref": ref(h), "rerank": h.rerank} for h in hits], "memory": memory}

    def lookup_entity(self, subject: str, predicate: str) -> dict:
        claim_key = f"{subject}|{predicate}"
        versions = [r for r in self.store.by_claim(claim_key) if scope_matches(r, self.scope) and r.deleted_at is None and r.valid_from <= self.at]
        if not versions:
            raise KeyError(f"No entity for {claim_key}")
        current, _ = select(versions, self.scope, self.loop.policy, self.at)
        canonical = current[0] if current else None
        history = [{"ref": ref(r), "lifecycle": "scope_precedence" if live(r, self.at) else lifecycle(r, self.at), "content": r.content} for r in versions if canonical is None or ref(r) != ref(canonical)]
        lines = [f"current: {canonical.content}" if canonical else "current: none"]
        lines += [f"history ({h['lifecycle']}, v{h['ref'][2]}): {h['content']}" for h in history]
        memory = self.loop.add(self._result_row("lookup_entity", "\n".join(lines), [ref(r) for r in versions]))
        return {"current": ref(canonical) if canonical else None, "history": history, "memory": memory}

    def expand(self, memory_id_: str) -> dict:
        issued = self.issued_pointers.get(memory_id_)
        if issued is None:
            raise KeyError("expand is only valid for a pointer issued in the current window")
        row = self.store.get(*ref(issued))
        if row is None or not scope_matches(row, self.scope) or not live(row, self.at) or row.content != issued.content:
            raise KeyError("issued pointer is no longer accessible at its recorded version")
        memory = self.loop.add(self._result_row("expand", row.content, [ref(row)]))
        return {"ref": ref(row), "memory": memory}

    def clarify(self, question: str) -> dict:
        # Without an elicitation channel the question is returned for the reply.
        return {"ask_user": question}
