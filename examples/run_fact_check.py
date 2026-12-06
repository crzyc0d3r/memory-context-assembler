"""Assemble the fact-check window, print the prompt and manifest, then replay it.

    python examples/run_fact_check.py [--intent fact_check|comparison] [--budget 5000]
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from context_assembler import BUDGET, assemble, save_manifest, replay  # noqa: E402
from context_assembler.manifest import explain  # noqa: E402
from context_assembler.retrieval import rerank  # noqa: E402
from examples.fact_check_corpus import AS_OF, QUESTION, SCOPE, build_store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent", default="fact_check", choices=list(BUDGET["shares"]))
    ap.add_argument("--budget", type=int, default=BUDGET["usable_context"], help="usable_context tokens")
    ap.add_argument("--out", default="results/fact_check_manifest.json")
    ap.add_argument("--quiet", action="store_true", help="skip printing the rendered prompt")
    args = ap.parse_args()

    store = build_store()
    policy = deepcopy(BUDGET)
    policy["usable_context"] = args.budget
    rows = rerank(QUESTION, store.rows())
    result = assemble(rows, SCOPE, intent=args.intent, policy=policy, at=AS_OF, scn=store.scn)

    if not args.quiet:
        print("=" * 78)
        print("DEVELOPER MESSAGE")
        print("=" * 78)
        print(result["request"]["input"][0]["content"])
        print("=" * 78)
        print("USER MESSAGE")
        print("=" * 78)
        print(result["request"]["input"][1]["content"])
        print()
    print("=" * 78)
    print("MANIFEST")
    print("=" * 78)
    print(explain(result["manifest"]))
    path = save_manifest(result, Path(args.out))
    print(f"\nmanifest written to {path}")

    # Replay: same SCN, same policy, same rerank scores -> same request hash.
    from context_assembler.manifest import load_manifest

    outcome = replay(store, load_manifest(path))
    print(f"replay ok={outcome['ok']} recorded={outcome.get('recorded_hash', '')[:12]} rebuilt={outcome.get('rebuilt_hash', '')[:12]}")
    return 0 if outcome["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
