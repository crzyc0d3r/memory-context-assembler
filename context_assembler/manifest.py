"""Persist the context manifest and rebuild a window from it later.

A round-zero manifest is metadata only: it names every row (table, id, version)
the model received, in which slice and tier, with its token count, plus every
exclusion and its rule. Tool rounds also retain rendered tool-result text and
source provenance so those requests can be rebuilt. Replay reads the rows at
the recorded SCN, checks
that every dependency is still authorised and undeleted *today*, re-runs the
assembler with the recorded policy, and compares request hashes.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .assembly import assemble
from .models import MemoryRow, dumps
from .selection import scope_matches
from .store import MemoryStore


def save_manifest(result: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"manifest": result["manifest"], "policy": result["policy"]}, indent=2, default=str))
    return path


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def replay(store: MemoryStore, record: dict, compressions: Optional[Dict[tuple, MemoryRow]] = None) -> dict:
    """Rebuild the request from the recorded SCN and report whether hashes match."""
    manifest, policy = record["manifest"], record["policy"]
    rows = store.rows_at(manifest["scn"])
    by_ref = {(r.kind, r.id, r.version): r for r in rows}
    present = {(r.kind, r.id, r.version): r for r in store.rows()}
    problems = []
    for dep in manifest["dependencies"]:
        key = tuple(dep)
        if key not in by_ref:
            problems.append({"ref": dep, "problem": "missing_at_scn"})
            continue
        now = present.get(key)
        if now is None or now.deleted_at is not None:
            problems.append({"ref": dep, "problem": "deleted_since"})
        elif not scope_matches(now, manifest["scope"]):
            problems.append({"ref": dep, "problem": "no_longer_authorised"})
    if problems:
        return {"ok": False, "problems": problems}
    # Reuse the recorded rerank scores instead of re-running retrieval.
    scores = {tuple(c["ref"]): c["rerank"] for c in manifest["candidate_scores"]}
    for r in rows:
        r.rerank = scores.get((r.kind, r.id, r.version), 0.0)
    rebuilt = assemble(
        rows,
        manifest["scope"],
        intent=manifest["intent"],
        policy=policy,
        at=datetime.fromisoformat(manifest["evaluation_time"]),
        scn=manifest["scn"],
        model=manifest["model"],
        compressions=compressions,
        round_number=manifest["round"],
        required_refs=manifest["required_refs"],
        tool_memories=manifest.get("tool_results", []),
    )
    same = rebuilt["manifest"]["request_hash"] == manifest["request_hash"]
    return {
        "ok": same,
        "problems": [] if same else [{"problem": "request_hash_mismatch"}],
        "recorded_hash": manifest["request_hash"],
        "rebuilt_hash": rebuilt["manifest"]["request_hash"],
        "rebuilt": rebuilt,
    }


def explain(manifest: dict) -> str:
    """Human-readable summary of a manifest."""
    lines = [
        f"intent={manifest['intent']} scn={manifest['scn']} tokenizer={manifest['tokenizer']}",
        f"dynamic budget={manifest['available_dynamic_tokens']} tokens; serialized={manifest['local_text_tokens']} tokens",
        "",
        f"included ({len(manifest['memories'])}):",
    ]
    for m in manifest["memories"]:
        lines.append(f"  {m['position']:>2}. {m['slice']:<16} {m['type']:<13} {m['status']:<11} {m['tier']:<7} {m['tokens']:>4} tok  {m['ref']}")
    lines.append("")
    lines.append(f"excluded ({len(manifest['excluded'])}):")
    for e in manifest["excluded"]:
        detail = f" ({e['detail']})" if e.get("detail") else ""
        lines.append(f"  - {e['rule']}{detail}: {e['ref']}")
    lines.append("")
    lines.append("allocation:")
    for name, a in manifest["allocation"].items():
        lines.append(f"  {name:<16} base={a['base']:>4} carry_in={a['carry_in']:>4} used={a['used']:>4}")
    return "\n".join(lines)
