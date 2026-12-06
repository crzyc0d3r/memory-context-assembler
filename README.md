# memory-context-assembler

A context assembler for agent memory: the step **after retrieval** that decides
what actually enters the prompt, labels each piece with its status, fits
everything under a fixed layout and token budget, and records exactly what the
model received and why.

Pure Python, standard library only (optional `tiktoken` for exact token counts,
optional `fastmcp` to expose the tools over MCP).

## Why

Retrieval can find the right fact and the prompt can still contain several older
versions of it. An agent pulls a current fact, a conversation, an episode
summary and a document; if the application pastes them all in as ordinary text,
the model has to work out which one is the latest.

The built-in scenario makes this concrete. A paper reported a benchmark score of
**0.92**, then its authors corrected it to **0.78** after finding a
data-contamination bug. Retrieval finds the corrected 0.78 — but a July summary,
an old chat turn and the original paper chunk still say 0.92.

The assembler:

1. **Removes** records that are out of scope, superseded, deleted or not yet
   valid, and exact duplicates (each exclusion is recorded with a rule name).
2. **Resolves precedence**: the current canonical fact wins; within one claim the
   narrowest scope wins.
3. **Keeps history useful**: the July summary stays in the window as
   `historical`, with an annotation pointing at the current fact — and the
   corrected fact is then *required* at full size. If it cannot fit, assembly
   fails instead of silently dropping it.
4. **Ranks and fits** what remains into a fixed slice layout under a token
   budget, degrading candidates `full → summary → pointer` and rolling unused
   budget forward.
5. **Writes a manifest** that lets you rebuild the request later from a
   point-in-time snapshot and compare hashes. Round zero records metadata only;
   tool rounds also retain the rendered tool-result text and source references.

In the scenario, 7 pieces are excluded (6 by lifecycle, 1 duplicate) and the
other 16 fit at full length.

## Architecture

```mermaid
flowchart LR
    subgraph Store["MemoryStore (versioned rows)"]
        G[guideline / persona / tool rows]
        E[entity & workflow facts<br/>claim keys, versions]
        K[knowledge-base chunks]
        S[episode summaries]
        C[conversation turns]
    end
    Q[question] --> R
    Store --> R[retrieval.rerank<br/>lexical score → rerank ∈ 0..1]
    R --> SEL[selection.select]
    SEL -->|scope| X1[(dropped silently)]
    SEL -->|lifecycle<br/>scope_precedence<br/>exact_text_duplicate| X2[(excluded + rule)]
    SEL -->|annotate superseded sources| CAND[candidates + priority]
    CAND --> ASM[assembly.assemble]
    POL[policy BUDGET<br/>reserves · shares · overflow order] --> ASM
    ASM -->|fixed slices| F[guidelines · persona · tools · question]
    ASM -->|dynamic slices<br/>full → summary → pointer| D[durable_facts · evidence<br/>recalled_history · volatile_tail]
    F & D --> REQ[request<br/>developer + user messages + tools]
    ASM --> MAN[context_manifest<br/>memories · excluded · allocation · hashes]
    MAN --> REP[manifest.replay<br/>rows_at SCN → rebuild → compare hash]
    TOOLS[tools.MemoryManager<br/>search_memory · lookup_entity · expand · clarify] -->|tool_results slice<br/>LoopBudget| ASM
```

### Budget arithmetic (default policy, `usable_context = 5000`)

| Step | Tokens |
|---|---|
| Reserves: output 400 + tool results 1000 + request framing 500 | −1900 |
| Fixed slices (guidelines, persona, tool surface, question) | measured; fail if they do not fit |
| Remainder split by intent — fact-check: durable 40 % · evidence 25 % · history 10 % · tail 25 %; comparison: 15 / 60 / 5 / 20 | per-slice `base` |
| Unused share passes forward in `overflow_order`: evidence → durable facts → volatile tail → recalled history | `carry_in` |

Priority inside a slice = `0.60 × rerank + 0.25 × confidence + 0.15 × recency`
(60-day exponential recency). Ties break on priority, `valid_from`, kind, id.
Scores order candidates; they are not probabilities that a claim is correct.

### Layout (most stable → most volatile)

`guidelines · persona · tools │ durable_facts · evidence · recalled_history · volatile_tail · tool_results · question`

The cache boundary sits after the tool surface. The volatile tail is ordered
chronologically, not by relevance.

## Code map

| Path | Responsibility |
|---|---|
| `context_assembler/__init__.py` | Public package exports for the row/store models, policy, selection, assembly and replay functions. |
| `context_assembler/models.py` | `MemoryRow` (kind, id, version, validity window, soft delete, scope keys, confidence, claim key, meta), stable `ref()` and the short `memory_id()` shown to the model, canonical JSON + SHA-256 helpers. |
| `context_assembler/policy.py` | `BUDGET` policy (reserves, weights, per-intent shares, overflow order), `SLICE_ORDER`, authority ranking for dedup, degradation `TIERS`, the developer "# Memory" instructions. |
| `context_assembler/store.py` | `MemoryStore`: versioned rows, `correct()` (new version, old one closed), `delete()` (soft), `commit()` → SCN snapshots, `rows_at(scn)` flashback reads, claim/history lookups. |
| `context_assembler/retrieval.py` | Dependency-free BM25 + logistic squash that sets `rerank ∈ [0,1]` on retrievable rows; `search()` for the tool. Swap for a real hybrid retriever + cross-encoder. |
| `context_assembler/selection.py` | `select()`: scope filter, lifecycle exclusions (with reason), claim precedence, annotations for rows built from superseded facts, exact-text dedup keeping the most authoritative copy, priority scoring. |
| `context_assembler/assembly.py` | `render()` (XML `<memory>` with status + annotations), `fit_slice()` greedy tiered fitting, `assemble()` budget arithmetic → request + manifest, `BudgetError`, `LoopBudget` for tool rounds. |
| `context_assembler/manifest.py` | `save_manifest()`, `replay()` (dependency re-authorisation, rows at the recorded SCN, recorded tool-result restoration, hash comparison), `explain()` pretty-printer. |
| `context_assembler/tools.py` | `tool_rows()` (tool definitions stored as versioned memory) and `MemoryManager` with `search_memory`, `lookup_entity` (same scope precedence as assembly), `expand` (current-window pointers re-authorised at their issued version), `clarify`. |
| `context_assembler/tokens.py` | `count_tokens()` via `tiktoken o200k_base` when available, else a deterministic word-level approximation (`CONTEXT_ASSEMBLER_TOKENIZER=approx` forces it). |
| `examples/__init__.py` | Marks the runnable examples as an importable package. |
| `examples/fact_check_corpus.py` | Synthetic corpus for the 0.92 → 0.78 scenario, including one row for every exclusion rule and one row for another tenant. |
| `examples/run_fact_check.py` | Builds the window, prints the prompt + manifest, saves it, replays it. `--intent`, `--budget`. |
| `examples/run_tool_loop.py` | Tight budget → pointers; then `lookup_entity`, `expand`, `search_memory` under the cumulative loop budget. |
| `mcp_server.py` | Optional FastMCP server that registers the four tools from the active toolbox rows. |
| `tests/test_assembler.py` | 25 tests: counts, lifecycle reasons, annotation + required fact, tenant isolation, dedup authority, layout, budgets, degradation, time travel, store history, scope precedence, pointer revocation, and round-zero/tool-round replay with source re-authorisation. |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q                       # 25 tests; approximate-token fixtures

python examples/run_fact_check.py         # full prompt + manifest + replay
python examples/run_fact_check.py --intent comparison --quiet
python examples/run_fact_check.py --budget 3300 --quiet   # tokenizer-dependent fit
python examples/run_tool_loop.py

# optional MCP surface
pip install fastmcp && python mcp_server.py
```

The tests select the approximate tokenizer by default so their budgets and
pointer assertions are deterministic. The CLI uses `tiktoken` when available
(installed by `requirements.txt`). With `o200k_base`, all 16 memories can fit
at budget 3300; the tool-loop example then skips pointer expansion. To reproduce
the approximate sample counts and its pointer degradation, set
`CONTEXT_ASSEMBLER_TOKENIZER=approx` before running the examples: use
`$env:CONTEXT_ASSEMBLER_TOKENIZER='approx'` in PowerShell, or
`export CONTEXT_ASSEMBLER_TOKENIZER=approx` in Bash. The 25-test fixture result
does not establish that the same token thresholds hold with the exact tokenizer.

Sample manifest output with the approximate tokenizer:

```
included (16):
   0. durable_facts    entity        current     full      74 tok  ['entity', 'ent_helios_beir', 2]
   ...
   7. recalled_history summary       historical  full     146 tok  ['summary', 'sum_july_review', 1]
   ...
excluded (7):
  - lifecycle (superseded_or_expired): ['guideline', 'context_rules', 1]
  - lifecycle (superseded_or_expired): ['tool', 'tool_expand', 1]
  - lifecycle (superseded_or_expired): ['entity', 'ent_helios_beir', 1]
  - lifecycle (superseded_or_expired): ['entity', 'ent_helios_latency', 1]
  - lifecycle (deleted): ['entity', 'ent_helios_license', 1]
  - lifecycle (not_yet_valid): ['entity', 'ent_helios_v3_plan', 1]
  - exact_text_duplicate: ['conversation', 'conv_pasted_summary', 1]
replay ok=True
```

And the historical summary as the model sees it:

```xml
<memory id="B944d624dc8" type="summary" status="historical">
  <annotation current_fact_id="B6e7b0b5f5e">This memory used an earlier fact. Current canonical fact: Helios-RAG scores 0.78 nDCG@10 on BEIR after the authors corrected a data-contamination bug (paper v2, 20 Aug 2026).</annotation>
  <content>July review: the team adopted Helios-RAG as the retrieval baseline because the paper reported 0.92 nDCG@10 on BEIR, well ahead of Atlas-Retriever.</content>
</memory>
```

## Using it with your own data

* Load your rows into `MemoryStore` (or implement the same `rows()` /
  `rows_at(scn)` interface over a real database with row-level security and
  flashback/temporal queries).
* Replace `retrieval.rerank` with your retriever + reranker; keep scores in
  `[0, 1]`.
* Store the budget policy as a `guideline` row so it is versioned and scoped
  like everything else (the example does this with `context_budget`).
* Persist `result["manifest"]` next to the conversation event. Replaying needs
  the rows at the recorded SCN, the recorded policy and scores, and the same
  renderer/selection versions.

Tool-round manifests contain tool-result text and need the same access controls
as the original conversation. Replay re-authorises every recorded source before
restoring those results; it does not call the tools again. Sources must already
exist in the recorded SCN. Keep that snapshot and the tokenizer available for a
matching replay; this example does not persist the in-memory store across runs.
Registering a new window replaces the previous window's expandable pointers.

Token counts in the manifest are only as exact as the tokenizer: install
`tiktoken` for `o200k_base` counts, or use your provider's counting endpoint.

## Based on

The design follows the companion notebook in Oracle's developer hub,
[`notebooks/context_assembly`](https://github.com/oracle-devrel/oracle-ai-developer-hub/tree/d6f27e808b089afd486d2ef7383596363d2bc500/notebooks/context_assembly),
which implements the same assembler on Oracle Database 23ai (VPD scoping,
AI Vector Search + BGE reranking, SCN-based replay). This project keeps the
selection, budgeting, rendering and manifest logic and swaps the database and
reranker for in-memory, dependency-free stand-ins so the pipeline runs anywhere.
Tokenizer reference: [openai/tiktoken](https://github.com/openai/tiktoken).
