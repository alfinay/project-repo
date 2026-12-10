from math import isfinite


VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")
TAGS = (
    "numerical_inconsistency", "unsupported_generalization",
    "evidence_missing_or_incomplete", "comparison_not_supported",
    "mismatched_experimental_conditions", "other",
)
INSTRUCTIONS = """Return verdict, confidence (number 0 to 1), predicted_eids (array
of unique cited block IDs), issue_tags (array), and rationale_short (short
nonempty explanation). Verdicts: warranted (fully supported), overclaimed
(only a narrower conclusion is supported), contradicted (evidence shows the
opposite), insufficient (evidence is inadequate). Cite only supplied IDs.
Use these issue tags when applicable: """ + ", ".join(TAGS)


def validate_prediction(answer, blocks):
    expected = {"verdict", "confidence", "predicted_eids", "issue_tags", "rationale_short"}
    if not isinstance(answer, dict) or set(answer) != expected:
        raise ValueError("Unexpected prediction fields")
    if answer["verdict"] not in VERDICTS:
        raise ValueError("Invalid verdict")
    confidence = answer["confidence"]
    if type(confidence) not in (int, float) or not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    for field, allowed in (
        ("predicted_eids", {block["bid"] for block in blocks}),
        ("issue_tags", TAGS),
    ):
        values = answer[field]
        if not isinstance(values, list) or not all(isinstance(item, str) and item in allowed for item in values):
            raise ValueError(f"Invalid {field}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field}")
    if not isinstance(answer["rationale_short"], str) or not answer["rationale_short"].strip():
        raise ValueError("Missing explanation")
    return answer
