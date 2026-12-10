"""Single-pass LLM baseline with transparent context-budget control."""

from __future__ import annotations

import os

from .model_client import call_validated
from .paper_loader import render_blocks
from .retrieval import retrieve_blocks
from .validation import INSTRUCTIONS, validate_prediction


def predict(claim: str, blocks: list[dict], call):
    max_chars = int(os.environ.get("SCIAUDIT_BASELINE_MAX_CHARS", "32000"))
    rendered = render_blocks(blocks)
    used_blocks = blocks
    strategy = "full_article"
    if max_chars > 0 and len(rendered) > max_chars:
        used_blocks, _ = retrieve_blocks(claim, blocks, limit=16, method="tfidf")
        rendered = render_blocks(used_blocks)
        strategy = "tfidf_top16_budget"
    prompt = f"{INSTRUCTIONS}\nClaim: {claim}\nArticle content:\n{rendered}"
    prediction = call_validated(call, prompt, used_blocks, validate_prediction)
    meta = {
        "strategy": strategy,
        "used_blocks": len(used_blocks),
        "total_blocks": len(blocks),
        "coverage_ratio": round(len(used_blocks) / max(len(blocks), 1), 3),
        "prompt_chars": len(prompt),
    }
    return prediction, meta
