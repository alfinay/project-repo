from .paper_loader import render_blocks
from .validation import INSTRUCTIONS, validate_prediction


def predict(claim, blocks, call):
    prompt = f"{INSTRUCTIONS}\nClaim: {claim}\nFull article:\n{render_blocks(blocks)}"
    return validate_prediction(call(prompt), blocks)
