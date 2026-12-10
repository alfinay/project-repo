import os

from .paper_loader import render_blocks
from .retrieval import select_blocks
from .validation import INSTRUCTIONS, validate_prediction


def predict(claim, blocks, call):
    max_chars = int(os.environ.get("SCIAUDIT_BASELINE_MAX_CHARS", "24000"))
    rendered = render_blocks(blocks)
    used_blocks = blocks
    if max_chars > 0 and len(rendered) > max_chars:
        used_blocks = select_blocks(claim, blocks, limit=18)
        rendered = render_blocks(used_blocks)
    prompt = f"{INSTRUCTIONS}\nClaim: {claim}\nArticle content:\n{rendered}"
    return validate_prediction(call(prompt), used_blocks)
