"""Schema validation and prompt instructions for SciAudit predictions."""

from __future__ import annotations

from math import isfinite


VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")
TAGS = (
    "numerical_inconsistency",
    "unsupported_generalization",
    "evidence_missing_or_incomplete",
    "comparison_not_supported",
    "mismatched_experimental_conditions",
    "other",
)

INSTRUCTIONS = (
    "Audit the scientific claim strictly against the supplied article blocks (do NOT use outside knowledge).\n"
    "Return ONLY a single JSON object with EXACTLY these 5 keys:\n"
    '{"verdict": "warranted|overclaimed|contradicted|insufficient", '
    '"confidence": 0.0_to_1.0, '
    '"predicted_eids": ["bXXX"], '
    '"issue_tags": [], '
    '"rationale_short": "concise explanation citing exact numbers/blocks"}\n'
    "Verdict rules:\n"
    "- warranted: supplied blocks clearly confirm the claim with matching numbers and scope.\n"
    "- overclaimed: blocks support a narrower/weaker conclusion or have counterexamples/caveats contradicting universal wording.\n"
    "- contradicted: blocks directly contradict the claim.\n"
    "- insufficient: blocks lack enough evidence (or units/metrics are ambiguous) to verify or refute.\n"
    "Citation rules:\n"
    "- predicted_eids MUST contain ONLY the 1 to 4 most directly relevant block IDs from the supplied blocks (empty [] allowed for insufficient).\n"
    "- NEVER list all supplied block IDs; be selective and cite only blocks that directly verify or refute the claim.\n"
    "- issue_tags MUST be [] when verdict is warranted (unless a concrete caveat applies), and may only use: "
    + ", ".join(TAGS)
    + "."
)


def normalize_prediction(answer: dict, blocks: list[dict]) -> dict:
    """Clean minor formatting artifacts without inventing IDs or altering verdict semantics."""
    if not isinstance(answer, dict):
        return answer
    cleaned = dict(answer)
    allowed_bids = {block["bid"] for block in blocks}

    if isinstance(cleaned.get("verdict"), str):
        cleaned["verdict"] = cleaned["verdict"].strip().lower()

    if "confidence" not in cleaned and {"verdict", "predicted_eids", "issue_tags", "rationale_short"}.issubset(set(cleaned)):
        cleaned["confidence"] = 0.5
    elif isinstance(cleaned.get("confidence"), str):
        try:
            cleaned["confidence"] = float(cleaned["confidence"])
        except ValueError:
            pass

    if "issue_tags" not in cleaned and {"verdict", "predicted_eids", "rationale_short"}.issubset(set(cleaned)):
        cleaned["issue_tags"] = []

    if isinstance(cleaned.get("predicted_eids"), list):
        seen = set()
        deduped = []
        for item in cleaned["predicted_eids"]:
            if isinstance(item, str):
                s = item.strip().strip("[]")
                if s in allowed_bids and s not in seen:
                    seen.add(s)
                    deduped.append(s)
                elif s and s not in allowed_bids:
                    # Preserve invalid bid so strict validation catches hallucinations
                    deduped.append(s)
        cleaned["predicted_eids"] = deduped

    if isinstance(cleaned.get("issue_tags"), list):
        seen = set()
        tags = []
        for item in cleaned["issue_tags"]:
            if isinstance(item, str):
                t = item.strip()
                if t in TAGS and t not in seen:
                    seen.add(t)
                    tags.append(t)
        cleaned["issue_tags"] = tags

    # Drop unexpected extra keys only if required 5 are present (e.g., change_reason handled separately)
    expected = {"verdict", "confidence", "predicted_eids", "issue_tags", "rationale_short"}
    if expected.issubset(set(cleaned)):
        cleaned = {k: cleaned[k] for k in expected}

    return cleaned


def validate_prediction(answer, blocks):
    answer = normalize_prediction(answer, blocks)
    expected = {"verdict", "confidence", "predicted_eids", "issue_tags", "rationale_short"}
    if not isinstance(answer, dict) or set(answer) != expected:
        raise ValueError(f"Unexpected prediction fields: {list(answer) if isinstance(answer, dict) else type(answer)}")
    if answer["verdict"] not in VERDICTS:
        raise ValueError(f"Invalid verdict: {answer['verdict']!r}")
    confidence = answer["confidence"]
    if type(confidence) not in (int, float) or not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence: {confidence!r}")
    for field, allowed in (
        ("predicted_eids", {block["bid"] for block in blocks}),
        ("issue_tags", TAGS),
    ):
        values = answer[field]
        if not isinstance(values, list) or not all(isinstance(item, str) and item in allowed for item in values):
            raise ValueError(f"Invalid {field}: {values!r}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field}")
    if not isinstance(answer["rationale_short"], str) or not answer["rationale_short"].strip():
        raise ValueError("Missing explanation")
    return answer
