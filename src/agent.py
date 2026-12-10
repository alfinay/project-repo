import json

from .paper_loader import render_blocks
from .retrieval import select_blocks
from .validation import INSTRUCTIONS, validate_prediction


def predict(claim, blocks, call):
    candidates = select_blocks(claim, blocks)
    context = render_blocks(candidates)
    prompt = f"{INSTRUCTIONS}\nClaim: {claim}\nRetrieved article blocks:\n{context}"
    initial = validate_prediction(call(prompt), candidates)
    review = (
        f"{prompt}\nInitial prediction: {json.dumps(initial, ensure_ascii=False)}\n"
        "Independently verify the initial prediction against the blocks. "
        "Check scope, units, experimental conditions and counterexamples. "
        "Return the final prediction in the same format."
    )
    final = validate_prediction(call(review), candidates)
    return final, {"candidates": [block["bid"] for block in candidates], "initial": initial, "final": final}
