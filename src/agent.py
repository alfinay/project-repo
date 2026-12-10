"""Multi-stage SciAudit verification agent: Claim Analysis -> Retrieval -> Verification -> Self-check."""

from __future__ import annotations

from .claim_analysis import analyze_claim
from .model_client import call_validated
from .paper_loader import render_blocks
from .retrieval import retrieve_blocks
from .self_check import build_self_check_prompt, maybe_reretrieve, run_programmatic_checks
from .validation import INSTRUCTIONS, validate_prediction


def predict(
    claim: str,
    blocks: list[dict],
    call,
    enable_self_check: bool = True,
    limit: int = 12,
    retriever_method: str = "bm25",
):
    # Stage 1: Claim analysis
    analysis = analyze_claim(claim)

    # Stage 2: Retrieval across all blocks of the paper
    candidates, ranked_log = retrieve_blocks(
        claim, blocks, limit=limit, method=retriever_method, analysis=analysis
    )
    context = render_blocks(candidates)
    prompt = (
        f"{INSTRUCTIONS}\n"
        f"Claim: {claim}\n"
        f"Claim analysis: numbers={analysis['numbers']}, references={analysis['references']}, "
        f"scope_cues={analysis['scope_cues']}\n"
        f"Retrieved article blocks:\n{context}"
    )

    # Stage 3: Initial verification
    initial = call_validated(call, prompt, candidates, validate_prediction)
    checks = run_programmatic_checks(initial, candidates, analysis)

    if not enable_self_check:
        return initial, {
            "claim_analysis": analysis,
            "retriever": retriever_method,
            "candidates": [block["bid"] for block in candidates],
            "retrieval_scores": ranked_log,
            "initial": initial,
            "programmatic_checks": checks,
            "retried_retrieval": False,
            "extra_candidates": [],
            "final": initial,
            "self_check_enabled": False,
            "changed_by_self_check": False,
            "change_reason": None,
        }

    # Stage 4: Targeted re-retrieval + programmatic & LLM self-check
    extra_blocks = maybe_reretrieve(claim, blocks, candidates, analysis, checks, retriever_method)
    all_candidates = candidates + extra_blocks
    review_prompt = build_self_check_prompt(prompt, initial, checks, extra_blocks)
    final = call_validated(call, review_prompt, all_candidates, validate_prediction)

    changed = initial != final
    reasons = []
    if initial["verdict"] != final["verdict"]:
        reasons.append(f"verdict: {initial['verdict']} -> {final['verdict']}")
    if set(initial["predicted_eids"]) != set(final["predicted_eids"]):
        reasons.append(f"predicted_eids: {len(initial['predicted_eids'])} -> {len(final['predicted_eids'])} blocks")
    if extra_blocks:
        reasons.append(f"added {len(extra_blocks)} re-retrieved blocks")

    return final, {
        "claim_analysis": analysis,
        "retriever": retriever_method,
        "candidates": [block["bid"] for block in all_candidates],
        "retrieval_scores": ranked_log,
        "initial": initial,
        "programmatic_checks": checks,
        "retried_retrieval": bool(extra_blocks),
        "extra_candidates": [b["bid"] for b in extra_blocks],
        "final": final,
        "self_check_enabled": True,
        "changed_by_self_check": changed,
        "change_reason": "; ".join(reasons) if reasons else None,
    }
