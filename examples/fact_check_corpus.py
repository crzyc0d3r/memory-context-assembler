"""Synthetic corpus for the fact-check scenario.

Story: a paper reported Helios-RAG at 0.92 nDCG@10 on BEIR in July. In August
its authors found a data-contamination bug and corrected the figure to 0.78.
Retrieval finds the corrected fact, but a July episode summary, an old chat turn
and the original paper chunk all still say 0.92. All names and numbers are made up.

The corpus deliberately contains rows that each exclusion rule should catch:
superseded versions, a deleted row, a not-yet-valid row, an old tool/guideline
version, an exact-duplicate chat turn, and one row for another tenant.
"""

from __future__ import annotations

import json
from datetime import datetime

from context_assembler import MemoryRow, MemoryStore, BUDGET
from context_assembler.tools import tool_rows

AS_OF = datetime(2026, 9, 28, 12)
SCOPE = {"tenant_id": "acme", "user_id": "user:jane@acme.com", "agent_id": "agent:research_v1", "thread_id": "thread_demo"}
QUESTION = "For the retrieval side, is Helios-RAG still the one to beat? You told us it scored 0.92 on BEIR."

JULY = datetime(2026, 7, 1)
CORRECTION = datetime(2026, 8, 20, 9)


def thread(**kw):
    base = dict(user_id=SCOPE["user_id"], agent_id=SCOPE["agent_id"], thread_id=SCOPE["thread_id"])
    base.update(kw)
    return base


def build_store() -> MemoryStore:
    store = MemoryStore()

    # --- fixed slices ----------------------------------------------------------
    store.add(
        MemoryRow("guideline", "context_rules", "Answer research questions with the current canonical figure and say when a figure was corrected.", agent_id=SCOPE["agent_id"], valid_from=JULY, meta={"key": "context_rules"}),
        MemoryRow("guideline", "context_budget", json.dumps(BUDGET, sort_keys=True), agent_id=SCOPE["agent_id"], valid_from=JULY, meta={"key": "context_budget"}),
        MemoryRow("persona", "persona_research", "You are a retrieval-systems research assistant for the ACME platform team. Be precise and cite memory ids.", agent_id=SCOPE["agent_id"], valid_from=JULY),
        MemoryRow("question", "q_current", QUESTION, valid_from=AS_OF, **thread()),
    )
    # A corrected guideline: v1 is closed, v2 is live (v1 -> lifecycle exclusion).
    store.correct("guideline", "context_rules", "Answer research questions with the current canonical figure, name the source version, and say when a figure was corrected.", datetime(2026, 7, 15))
    store.extend(tool_rows(SCOPE["agent_id"]))
    # The expand tool was re-described once (v1 -> lifecycle exclusion).
    store.correct("tool", "tool_expand", "Expand a pointer issued in the current window into its full text.", datetime(2026, 8, 1))

    # --- durable facts ---------------------------------------------------------
    helios = MemoryRow(
        "entity", "ent_helios_beir",
        "Helios-RAG reports 0.92 nDCG@10 on BEIR (paper v1, July 2026).",
        claim_key="model:helios-rag|beir_ndcg10", valid_from=JULY, confidence=0.9,
        meta={"subject": "model:helios-rag", "predicate": "beir_ndcg10", "title": "Helios-RAG BEIR score"},
        **thread(thread_id=None),
    )
    store.add(helios)
    store.correct(
        "entity", "ent_helios_beir",
        "Helios-RAG scores 0.78 nDCG@10 on BEIR after the authors corrected a data-contamination bug (paper v2, 20 Aug 2026).",
        CORRECTION, confidence=0.97,
    )
    store.add(MemoryRow("entity", "ent_helios_latency", "Helios-RAG p95 query latency is 410 ms on the shared eval cluster.", claim_key="model:helios-rag|latency_p95", valid_from=JULY, confidence=0.8, meta={"subject": "model:helios-rag", "predicate": "latency_p95"}, **thread(thread_id=None)))
    store.correct("entity", "ent_helios_latency", "Helios-RAG p95 query latency is 365 ms after the August index rebuild.", datetime(2026, 8, 25), confidence=0.85)
    store.add(
        MemoryRow("entity", "ent_atlas_beir", "Atlas-Retriever scores 0.81 nDCG@10 on BEIR (September 2026 run).", claim_key="model:atlas-retriever|beir_ndcg10", valid_from=datetime(2026, 9, 10), confidence=0.9, meta={"subject": "model:atlas-retriever", "predicate": "beir_ndcg10"}, **thread(thread_id=None)),
        MemoryRow("entity", "ent_eval_protocol", "Team retrieval benchmarks use BEIR nDCG@10 with the frozen September query split.", claim_key="team:retrieval|eval_protocol", valid_from=datetime(2026, 9, 1), confidence=0.95, meta={"subject": "team:retrieval", "predicate": "eval_protocol"}, agent_id=SCOPE["agent_id"]),
        MemoryRow("workflow", "wf_benchmark_refresh", "Benchmark refresh workflow: 1) pull the latest paper version, 2) re-run BEIR on the frozen split, 3) update the entity fact and close the old version, 4) post the diff to the retrieval channel.", claim_key="workflow:benchmark_refresh", valid_from=JULY, confidence=0.9, agent_id=SCOPE["agent_id"]),
        # Deleted and not-yet-valid rows -> lifecycle exclusions.
        MemoryRow("entity", "ent_helios_license", "Helios-RAG weights are released under a research-only licence.", claim_key="model:helios-rag|license", valid_from=JULY, deleted_at=datetime(2026, 9, 1), meta={"subject": "model:helios-rag", "predicate": "license"}, **thread(thread_id=None)),
        MemoryRow("entity", "ent_helios_v3_plan", "Helios-RAG v3 is scheduled to publish BEIR numbers in mid-October.", claim_key="model:helios-rag|v3_plan", valid_from=datetime(2026, 10, 15), meta={"subject": "model:helios-rag", "predicate": "v3_plan"}, **thread(thread_id=None)),
        # Another tenant's row: dropped by scope, never reported.
        MemoryRow("entity", "ent_other_tenant", "Helios-RAG scores 0.99 on our private benchmark.", tenant_id="globex", claim_key="model:helios-rag|beir_ndcg10", valid_from=JULY),
    )

    # --- evidence (knowledge-base chunks) ----------------------------------------
    store.add(
        MemoryRow("kb", "kb_paper_v2_abstract", "Helios-RAG paper, version 2 (20 August 2026), erratum: 'A data-contamination bug inflated our BEIR result. The corrected nDCG@10 is 0.78. All claims of state-of-the-art retrieval quality are withdrawn.'", valid_from=CORRECTION, confidence=0.9, meta={"title": "Helios-RAG paper v2 erratum"}),
        MemoryRow("kb", "kb_paper_v1_results", "Helios-RAG paper, version 1 (July 2026), Table 3: 'Helios-RAG achieves 0.92 nDCG@10 on BEIR, surpassing all dense retrievers evaluated.'", valid_from=JULY, confidence=0.9, meta={"title": "Helios-RAG paper v1 results table"}),
    )

    # --- recalled history (episode summaries) ------------------------------------
    july_summary_text = "July review: the team adopted Helios-RAG as the retrieval baseline because the paper reported 0.92 nDCG@10 on BEIR, well ahead of Atlas-Retriever."
    store.add(
        MemoryRow("summary", "sum_july_review", july_summary_text, valid_from=datetime(2026, 7, 20), confidence=0.8, meta={"title": "July retrieval review", "source_refs": [["entity", "ent_helios_beir", 1]]}, **thread(thread_id=None)),
        MemoryRow("summary", "sum_aug_incident", "August incident: the Helios-RAG authors published an erratum; the benchmark refresh workflow was triggered and the entity fact was corrected.", valid_from=datetime(2026, 8, 22), confidence=0.85, meta={"title": "August erratum incident"}, **thread(thread_id=None)),
        MemoryRow("summary", "sum_sept_planning", "September planning: compare Helios-RAG and Atlas-Retriever on the frozen split before the Q4 platform decision.", valid_from=datetime(2026, 9, 12), confidence=0.8, meta={"title": "September planning"}, **thread(thread_id=None)),
    )

    # --- volatile tail (recent conversation) -------------------------------------
    turns = [
        (1, "user", "We need a retrieval recommendation for the Q4 platform review."),
        (2, "assistant", "Understood. I will compare the candidates on BEIR nDCG@10 using the frozen split."),
        (3, "user", "Last time you said Helios-RAG was clearly ahead."),
        (4, "assistant", "That was based on the July paper; I will check whether anything changed since."),
        (5, "user", "Also note Atlas-Retriever shipped a new index in September."),
        (6, "assistant", "Noted; the September Atlas-Retriever run is in the durable facts."),
    ]
    for i, role, text in turns:
        store.add(MemoryRow("conversation", f"conv_turn_{i}", f"{role}: {text}", valid_from=datetime(2026, 9, 27, 10, i), confidence=0.6, meta={"turn_index": i, "role": role}, **thread()))
    # An old turn that pasted the July summary verbatim -> exact_text_duplicate.
    store.add(MemoryRow("conversation", "conv_pasted_summary", july_summary_text, valid_from=datetime(2026, 9, 27, 9, 50), confidence=0.6, meta={"turn_index": 0, "role": "user"}, **thread()))

    store.commit()
    return store
