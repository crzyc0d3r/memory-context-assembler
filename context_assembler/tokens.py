"""Token counting with an exact tokenizer when available and a stable fallback.

The real system counts tokens on the fully serialized request with the model's
own tokenizer (``tiktoken`` ``o200k_base`` here). The encoding file is fetched
from the network on first use, so an offline fallback keeps the assembler
deterministic in tests and sandboxes. Set ``CONTEXT_ASSEMBLER_TOKENIZER=approx``
to force the fallback.
"""

from __future__ import annotations

import math
import os
import re
from functools import lru_cache

ENCODING = "o200k_base"
_WORD = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


@lru_cache(maxsize=1)
def _encoder():
    if os.environ.get("CONTEXT_ASSEMBLER_TOKENIZER", "").lower() == "approx":
        return None
    try:  # pragma: no cover - depends on the environment
        import tiktoken

        return tiktoken.get_encoding(ENCODING)
    except Exception:
        return None


def tokenizer_name() -> str:
    return ENCODING if _encoder() is not None else "approx-words"


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:  # pragma: no cover - depends on the environment
        return len(enc.encode(text, disallowed_special=()))
    # Fallback: words and punctuation, with long words split roughly every 5 chars.
    total = 0
    for piece in _WORD.findall(text):
        total += max(1, math.ceil(len(piece) / 5)) if piece.isalnum() else 1
    return total
