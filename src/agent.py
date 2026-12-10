import json

from .paper_loader import render_blocks
from .retrieval import select_blocks
from .validation import INSTRUCTIONS, validate_prediction


def predict(claim, blocks, call, enable_self_check=True, limit=12):
    candidates = select_blocks(claim, blocks, limit=limit)
    context = render_blocks(candidates)
    prompt = f"{INSTRUCTIONS}\nClaim: {claim}\nRetrieved article blocks:\n{context}"
    initial = validate_prediction(call(prompt), candidates)
    if not enable_self_check:
        return initial, {
            "candidates": [block["bid"] for block in candidates],
            "initial": initial,
            "final": initial,
            "self_check_enabled": False,
            "changed_by_self_check": False,
        }
    review = (
        f"{prompt}\nInitial prediction: {json.dumps(initial, ensure_ascii=False)}\n"
        "Independently verify the initial prediction against the blocks. "
        "Check scope, units, experimental conditions and counterexamples. "
        "Return the final prediction in the same format."
    )
    final = validate_prediction(call(review), candidates)
    return final, {
        "candidates": [block["bid"] for block in candidates],
        "initial": initial,
        "final": final,
        "self_check_enabled": True,
        "changed_by_self_check": initial != final,
    }
