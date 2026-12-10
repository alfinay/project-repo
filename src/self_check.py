"""Stage 4: Programmatic + LLM self-check with targeted re-retrieval."""

from __future__ import annotations

import json

from .paper_loader import render_blocks
from .retrieval import retrieve_blocks


def run_programmatic_checks(prediction: dict, candidates: list[dict], analysis: dict) -> dict:
    """Check citation validity, numeric coverage, and over-citation deterministically."""
    by_bid = {b["bid"]: b["text"] for b in candidates}
    eids = prediction.get("predicted_eids", [])
    cited_text = " ".join(by_bid.get(bid, "") for bid in eids)

    numbers = analysis.get("numbers", [])
    matched_numbers = [n for n in numbers if n in cited_text or n.rstrip("%") in cited_text]
    missing_numbers = [n for n in numbers if n not in matched_numbers]
    num_coverage = (len(matched_numbers) / len(numbers)) if numbers else 1.0

    issues = []
    if not eids and prediction.get("verdict") != "insufficient":
        issues.append("missing_citations_for_non_insufficient_verdict")
    if len(eids) > 5:
        issues.append(f"over_citation ({len(eids)} blocks cited; prune to 1-4 most direct blocks)")
    if missing_numbers:
        issues.append(f"claim_numbers_not_found_in_cited_blocks: {missing_numbers}")

    needs_reretrieval = bool(missing_numbers and num_coverage < 0.5) or (
        not eids and prediction.get("verdict") != "insufficient"
    )
    return {
        "cited_count": len(eids),
        "number_coverage": round(num_coverage, 3),
        "matched_numbers": matched_numbers,
        "missing_numbers": missing_numbers,
        "issues": issues,
        "needs_reretrieval": needs_reretrieval,
    }


def build_self_check_prompt(
    base_prompt: str,
    initial: dict,
    checks: dict,
    extra_blocks: list[dict],
) -> str:
    extra_section = ""
    if extra_blocks:
        extra_section = "\nAdditional newly retrieved blocks:\n" + render_blocks(extra_blocks) + "\n"

    issues_str = "; ".join(checks["issues"]) if checks["issues"] else "none"
    return (
        f"{base_prompt}{extra_section}\n"
        f"Initial prediction: {json.dumps(initial, ensure_ascii=False)}\n"
        f"Programmatic audit flags: {issues_str}\n"
        "Perform a careful, conservative self-check against the supplied blocks:\n"
        "1. Keep the initial verdict if the cited blocks confirm the claim's numbers, metrics, and conditions. "
        "Change verdict ONLY if there is an explicit contradiction, an explicit counterexample in the blocks, or missing/ambiguous units.\n"
        "2. Do NOT downgrade a confirmed claim to overclaimed merely because it contains words like 'all', 'every', or 'best' if the blocks actually support that scope.\n"
        "3. Verify every cited bid exists in the supplied blocks and prune predicted_eids to ONLY the 1-4 most direct supporting/refuting blocks.\n"
        "Return the final JSON object in the exact same 5-key format."
    )


def maybe_reretrieve(
    claim: str,
    all_blocks: list[dict],
    current_candidates: list[dict],
    analysis: dict,
    checks: dict,
    retriever_method: str,
) -> list[dict]:
    """Fetch up to 4 additional blocks focused on missing numbers or references."""
    if not checks["needs_reretrieval"]:
        return []
    existing = {b["bid"] for b in current_candidates}
    boost_query = claim + " " + " ".join(checks["missing_numbers"]) + " " + " ".join(analysis.get("references", []))
    extra, _ = retrieve_blocks(
        boost_query,
        all_blocks,
        limit=4,
        method=retriever_method,
        analysis=analysis,
        exclude_bids=existing,
    )
    return extra
