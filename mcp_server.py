"""Expose the memory manager's four tools over MCP (optional).

    pip install fastmcp
    python mcp_server.py            # stdio transport

Tool definitions come from the active ``toolbox_memory`` rows for the caller's
scope, so the same versioned rows drive both the prompt's tool surface and the
MCP surface. Tenant identity is fixed server-side here (the demo scope); a real
deployment derives it from verified auth claims on each connection, never from
tool arguments.
"""

import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent))

from context_assembler import BUDGET, assemble  # noqa: E402
from context_assembler.retrieval import rerank  # noqa: E402
from context_assembler.tools import MemoryManager  # noqa: E402
from examples.fact_check_corpus import AS_OF, QUESTION, SCOPE, build_store  # noqa: E402


def build_manager() -> MemoryManager:
    store = build_store()
    manager = MemoryManager(store, SCOPE, at=AS_OF, policy=BUDGET)
    window = assemble(rerank(QUESTION, store.rows()), SCOPE, at=AS_OF, scn=store.scn)
    manager.register_pointers(window)
    return manager


def main() -> int:
    try:
        from fastmcp import FastMCP
        from pydantic import Field
    except ImportError:
        print("fastmcp is not installed: pip install fastmcp", file=sys.stderr)
        return 2
    manager = build_manager()
    mcp = FastMCP("context-assembly-memory")
    toolbox = manager.active_toolbox()
    schemas = {row.meta["name"]: row.meta["inputSchema"] for row in toolbox}

    def input_field(tool_name: str, argument: str):
        spec = schemas[tool_name]["properties"][argument]
        keys = {"minLength": "min_length", "maxLength": "max_length", "description": "description"}
        return Field(**{target: spec[source] for source, target in keys.items() if source in spec})

    def search_memory(query: Annotated[str, input_field("search_memory", "query")]) -> dict:
        return manager.search_memory(query)

    def lookup_entity(
        subject: Annotated[str, input_field("lookup_entity", "subject")],
        predicate: Annotated[str, input_field("lookup_entity", "predicate")],
    ) -> dict:
        return manager.lookup_entity(subject, predicate)

    def expand(memory_id: Annotated[str, input_field("expand", "memory_id")]) -> dict:
        return manager.expand(memory_id)

    def clarify(question: Annotated[str, input_field("clarify", "question")]) -> dict:
        return manager.clarify(question)

    handlers = {
        "search_memory": search_memory,
        "lookup_entity": lookup_entity,
        "expand": expand,
        "clarify": clarify,
    }
    for row in toolbox:
        name = row.meta["name"]
        mcp.tool(name=name, description=row.content)(handlers[name])
    mcp.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
