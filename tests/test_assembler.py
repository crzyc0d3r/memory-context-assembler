import os
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CONTEXT_ASSEMBLER_TOKENIZER", "approx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from context_assembler import BUDGET, BudgetError, MemoryRow, MemoryStore, assemble, select, ref  # noqa: E402
from context_assembler.manifest import replay, save_manifest, load_manifest  # noqa: E402
from context_assembler.retrieval import rerank  # noqa: E402
from context_assembler.selection import live, lifecycle  # noqa: E402
from context_assembler.tools import MemoryManager  # noqa: E402
from examples.fact_check_corpus import AS_OF, QUESTION, SCOPE, build_store  # noqa: E402


@pytest.fixture()
def store():
    return build_store()


@pytest.fixture()
def rows(store):
    return rerank(QUESTION, store.rows())


def rules(exclusions):
    return sorted(e["rule"] for e in exclusions)


def test_fact_check_window_counts(rows, store):
    result = assemble(rows, SCOPE, intent="fact_check", at=AS_OF, scn=store.scn)
    manifest = result["manifest"]
    assert len(manifest["memories"]) == 16
    assert len(manifest["excluded"]) == 7
    assert rules(manifest["excluded"]).count("lifecycle") == 6
    assert rules(manifest["excluded"]).count("exact_text_duplicate") == 1
    assert all(m["tier"] == "full" for m in manifest["memories"])


def test_current_fact_enters_and_old_version_is_excluded(rows, store):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    refs = [tuple(m["ref"]) for m in result["manifest"]["memories"]]
    assert ("entity", "ent_helios_beir", 2) in refs
    assert ("entity", "ent_helios_beir", 1) not in refs
    excluded = {tuple(e["ref"]): e for e in result["manifest"]["excluded"]}
    assert excluded[("entity", "ent_helios_beir", 1)]["detail"] == "superseded_or_expired"
    assert excluded[("entity", "ent_helios_license", 1)]["detail"] == "deleted"
    assert excluded[("entity", "ent_helios_v3_plan", 1)]["detail"] == "not_yet_valid"


def test_historical_summary_is_annotated_with_current_fact(rows, store):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    summary = next(m for m in result["memories"] if m["ref"][1] == "sum_july_review")
    assert summary["status"] == "historical"
    assert summary["annotation_refs"][0]["current"] == ["entity", "ent_helios_beir", 2]
    assert "0.78" in summary["text"] and "0.92" in summary["text"]
    # The current fact is required and therefore present at full size.
    assert ["entity", "ent_helios_beir", 2] in result["manifest"]["required_refs"]


def test_other_tenant_rows_never_appear(rows):
    candidates, exclusions = select(rows, SCOPE, BUDGET, AS_OF)
    seen = {r.id for r in candidates} | {e["ref"][1] for e in exclusions}
    assert "ent_other_tenant" not in seen


def test_duplicate_text_keeps_most_authoritative_copy(rows):
    candidates, exclusions = select(rows, SCOPE, BUDGET, AS_OF)
    dup = [e for e in exclusions if e["rule"] == "exact_text_duplicate"]
    assert dup == [{"ref": ["conversation", "conv_pasted_summary", 1], "rule": "exact_text_duplicate"}]
    assert any(r.id == "sum_july_review" for r in candidates)


def test_layout_order_and_chronological_tail(rows, store):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    slices = [m["slice"] for m in result["manifest"]["memories"]]
    assert slices == sorted(slices, key=["durable_facts", "evidence", "recalled_history", "volatile_tail"].index)
    tail = [m["ref"][1] for m in result["manifest"]["memories"] if m["slice"] == "volatile_tail"]
    assert tail == [f"conv_turn_{i}" for i in range(1, 7)]


def test_budget_arithmetic_and_overflow(rows, store):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    m = result["manifest"]
    alloc = m["allocation"]
    assert list(alloc) == BUDGET["overflow_order"]
    # Each slice's base share is floor(available * share).
    for name, a in alloc.items():
        assert a["base"] == int(m["available_dynamic_tokens"] * BUDGET["shares"]["fact_check"][name])
    # Carry-in equals what the previous slice left unused.
    names = list(alloc)
    for prev, nxt in zip(names, names[1:]):
        assert alloc[nxt]["carry_in"] == alloc[prev]["base"] + alloc[prev]["carry_in"] - alloc[prev]["used"]
    assert m["local_text_tokens"] + BUDGET["output_reserve"] + BUDGET["request_overhead_reserve"] <= BUDGET["usable_context"]


def test_tight_budget_degrades_to_pointers_then_excludes(rows, store):
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 3300
    result = assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn)
    tiers = {m["tier"] for m in result["manifest"]["memories"]}
    assert "pointer" in tiers
    assert any(e["rule"] == "slice_budget" for e in result["manifest"]["excluded"])
    # The required current fact is still at full size.
    helios = next(m for m in result["manifest"]["memories"] if m["ref"][1] == "ent_helios_beir")
    assert helios["tier"] == "full"


def test_required_fact_that_cannot_fit_fails_loudly(rows, store):
    policy = deepcopy(BUDGET)
    policy["shares"]["fact_check"] = {"durable_facts": 0.0, "evidence": 0.0, "recalled_history": 1.0, "volatile_tail": 0.0}
    policy["overflow_order"] = ["durable_facts", "evidence", "volatile_tail", "recalled_history"]
    with pytest.raises(BudgetError, match="Required canonical fact"):
        assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn)


def test_fixed_slices_exceeding_budget_fail(rows, store):
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 2500
    with pytest.raises(BudgetError, match="Fixed slices"):
        assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn)


def test_shares_must_sum_to_one(rows, store):
    policy = deepcopy(BUDGET)
    policy["shares"]["fact_check"]["evidence"] += 0.1
    with pytest.raises(BudgetError, match="sum to one"):
        assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn)


def test_evaluation_time_moves_the_window(store):
    # Before the correction the v1 fact is the live one and the summary needs no annotation.
    before = datetime(2026, 8, 1)
    rows = rerank(QUESTION, store.rows())
    for r in rows:
        if r.kind == "question":
            r.valid_from = before
    result = assemble(rows, SCOPE, at=before, scn=store.scn)
    refs = {tuple(m["ref"]) for m in result["manifest"]["memories"]}
    assert ("entity", "ent_helios_beir", 1) in refs and ("entity", "ent_helios_beir", 2) not in refs
    summary = next(m for m in result["memories"] if m["ref"][1] == "sum_july_review")
    assert summary["annotation_refs"] == []


def test_replay_reproduces_request_hash(rows, store, tmp_path):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    path = save_manifest(result, tmp_path / "m.json")
    outcome = replay(store, load_manifest(path))
    assert outcome["ok"], outcome
    assert outcome["rebuilt_hash"] == result["manifest"]["request_hash"]


def test_replay_detects_deletion_since_recording(rows, store, tmp_path):
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn)
    path = save_manifest(result, tmp_path / "m.json")
    store.delete("summary", "sum_july_review", datetime(2026, 10, 1))
    outcome = replay(store, load_manifest(path))
    assert not outcome["ok"]
    assert outcome["problems"][0]["problem"] == "deleted_since"


def test_store_corrections_keep_history():
    s = MemoryStore()
    s.add(MemoryRow("entity", "e", "v1 text", claim_key="k", valid_from=datetime(2026, 1, 1)))
    s.correct("entity", "e", "v2 text", datetime(2026, 2, 1))
    hist = s.history("entity", "e")
    assert [r.version for r in hist] == [1, 2]
    assert not live(hist[0], datetime(2026, 3, 1)) and live(hist[1], datetime(2026, 3, 1))
    assert lifecycle(hist[0], datetime(2026, 1, 15)) == "live"
    assert hist[1].meta["supersedes"] == ref(hist[0])
    scn = s.commit()
    s.delete("entity", "e", datetime(2026, 4, 1))
    assert all(r.deleted_at is None for r in s.rows_at(scn))


def test_tool_loop_budget(rows, store):
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 3300
    manager = MemoryManager(store, SCOPE, at=AS_OF, policy=policy)
    result = assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn)
    manager.register_pointers(result)
    out = manager.lookup_entity("model:helios-rag", "beir_ndcg10")
    assert out["current"] == ["entity", "ent_helios_beir", 2]
    assert out["history"][0]["lifecycle"] == "superseded_or_expired"
    with pytest.raises(KeyError):
        manager.expand("Bnotissued00")
    manager.search_memory("Atlas-Retriever")
    manager.search_memory("latency")
    assert manager.loop.rounds == 3
    with pytest.raises(BudgetError):
        manager.search_memory("one more")
    result = assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn, tool_memories=manager.loop.memories, round_number=3)
    assert [m["slice"] for m in result["manifest"]["memories"]][-3:] == ["tool_results"] * 3
    with pytest.raises(BudgetError, match="round limit"):
        assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn, round_number=4)


def test_lookup_uses_same_scope_precedence_as_selection():
    store = MemoryStore()
    store.add(
        MemoryRow("entity", "thread_fact", "Thread-specific fact", claim_key="subject|field", thread_id=SCOPE["thread_id"]),
        MemoryRow("entity", "tenant_fact", "Tenant default", claim_key="subject|field", version=10),
        MemoryRow("entity", "deleted_fact", "Deleted content", claim_key="subject|field", version=20, deleted_at=AS_OF),
    )
    manager = MemoryManager(store, SCOPE, at=AS_OF)
    selected, _ = select(store.rows(), SCOPE, BUDGET, AS_OF)
    result = manager.lookup_entity("subject", "field")
    assert result["current"] == ref(selected[0]) == ["entity", "thread_fact", 1]
    assert result["history"] == [{"ref": ["entity", "tenant_fact", 10], "lifecycle": "scope_precedence", "content": "Tenant default"}]
    assert "Deleted content" not in result["memory"]["text"]


def pointer_window(store):
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 3300
    manager = MemoryManager(store, SCOPE, at=AS_OF, policy=policy)
    result = assemble(rerank(QUESTION, store.rows()), SCOPE, policy=policy, at=AS_OF, scn=store.scn)
    manager.register_pointers(result)
    pointer_id = next(iter(manager.issued_pointers))
    return manager, pointer_id


def test_register_pointers_replaces_previous_window(store):
    manager, pointer_id = pointer_window(store)
    manager.register_pointers({"memories": []})
    with pytest.raises(KeyError, match="current window"):
        manager.expand(pointer_id)


@pytest.mark.parametrize("change", ["delete", "scope", "expire", "replace_content"])
def test_expand_reauthorises_exact_issued_version(store, change):
    manager, pointer_id = pointer_window(store)
    issued = manager.issued_pointers[pointer_id]
    row = store.get(*ref(issued))
    if change == "delete":
        store.delete(row.kind, row.id, AS_OF, version=row.version)
    elif change == "scope":
        row.tenant_id = "other-tenant"
    elif change == "expire":
        store.correct(row.kind, row.id, "New version", AS_OF)
    else:
        row.content = "Changed without a new version"
    with pytest.raises(KeyError, match="no longer accessible"):
        manager.expand(pointer_id)
    assert manager.loop.rounds == 0


def test_tool_round_replay_keeps_results_and_source_provenance(rows, store, tmp_path):
    manager = MemoryManager(store, SCOPE, at=AS_OF)
    tool_result = manager.lookup_entity("model:helios-rag", "beir_ndcg10")["memory"]
    result = assemble(rows, SCOPE, at=AS_OF, scn=store.scn, tool_memories=manager.loop.memories, round_number=1)
    path = save_manifest(result, tmp_path / "tool_manifest.json")
    recorded = load_manifest(path)
    assert recorded["manifest"]["tool_results"][0]["text"] == tool_result["text"]
    assert all(dep in result["manifest"]["dependencies"] for dep in tool_result["provenance"])
    outcome = replay(store, recorded)
    assert outcome["ok"], outcome
    assert outcome["rebuilt"]["request"] == result["request"]


@pytest.mark.parametrize("change", ["delete", "scope"])
def test_replay_reauthorises_tool_only_provenance(rows, store, change):
    policy = deepcopy(BUDGET)
    policy["usable_context"] = 3300
    manager = MemoryManager(store, SCOPE, at=AS_OF, policy=policy)
    manager.lookup_entity("model:helios-rag", "beir_ndcg10")
    result = assemble(rows, SCOPE, policy=policy, at=AS_OF, scn=store.scn, tool_memories=manager.loop.memories, round_number=1)
    old_ref = ["entity", "ent_helios_beir", 1]
    assert old_ref in result["manifest"]["tool_results"][0]["provenance"]
    assert old_ref not in [m["ref"] for m in result["manifest"]["memories"]]
    if change == "delete":
        store.delete(*old_ref[:2], AS_OF, version=old_ref[2])
    else:
        store.get(*old_ref).tenant_id = "other-tenant"
    outcome = replay(store, {"manifest": result["manifest"], "policy": result["policy"]})
    assert not outcome["ok"]
    assert any(p["ref"] == old_ref and p["problem"] == ("deleted_since" if change == "delete" else "no_longer_authorised") for p in outcome["problems"])
