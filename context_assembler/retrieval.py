"""Lexical relevance scoring used as the rerank signal.

The production design runs hybrid retrieval (vector + keyword) and then a
cross-encoder reranker whose logits are squashed to [0, 1]. This module keeps
the *interface* (every retrievable row gets ``rerank`` in [0, 1]) while using a
dependency-free BM25 so the rest of the pipeline can be exercised offline.
Swap :func:`rerank` for a real reranker without touching selection or assembly.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List

from .models import MemoryRow

RETRIEVABLE = {"entity", "workflow", "kb", "summary", "conversation"}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-\.]*")
_STOP = {
    "the", "a", "an", "is", "it", "to", "of", "on", "in", "for", "and", "or", "you", "us",
    "we", "our", "still", "one", "that", "this", "with", "as", "be", "was", "were", "told",
}


def tokenize(text: str) -> List[str]:
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if t.strip(".") not in _STOP]


def bm25_scores(query: str, docs: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    q = tokenize(query)
    toks = [tokenize(d) for d in docs]
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(len(t) for t in toks) / n or 1.0
    df = Counter()
    for t in toks:
        df.update(set(t))
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(t) / avgdl))
        scores.append(s)
    return scores


def squash(score: float, scale: float) -> float:
    """Map a raw score to (0, 1) with a logistic curve centred on ``scale``."""
    if scale <= 0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - scale) / (scale / 2)))


def rerank(query: str, rows: Iterable[MemoryRow]) -> List[MemoryRow]:
    """Set ``row.rerank`` for retrievable rows and return the rows."""
    rows = list(rows)
    pool = [r for r in rows if r.kind in RETRIEVABLE]
    raw = bm25_scores(query, [r.content for r in pool])
    scale = (max(raw) / 2) if raw and max(raw) > 0 else 0.0
    for r, s in zip(pool, raw):
        r.rerank = round(squash(s, scale), 4) if scale else 0.0
    for r in rows:
        if r.kind not in RETRIEVABLE:
            r.rerank = 0.0
    return rows


def search(query: str, rows: Iterable[MemoryRow], limit: int = 5) -> List[MemoryRow]:
    """Bounded keyword search used by the ``search_memory`` tool."""
    ranked = [r for r in rerank(query, rows) if r.kind in RETRIEVABLE and r.rerank > 0]
    ranked.sort(key=lambda r: (-r.rerank, r.kind, r.id))
    return ranked[:limit]
