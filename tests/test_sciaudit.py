"""Unit tests for SciAudit pipeline, claim analysis, hybrid/BM25 retrieval, self-check, and scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import agent, claim_analysis, paper_loader, retrieval, self_check, validation
import score
import validate


def test_load_paper_and_render():
    blocks = paper_loader.load_paper(ROOT / "data/examples/SYNTH_P01.json", "SYNTH_P01")
    assert len(blocks) >= 3
    rendered = paper_loader.render_blocks(blocks)
    assert "[b001," in rendered


def test_claim_analysis_extracts_numbers_refs_and_scope():
    res = claim_analysis.analyze_claim(
        "Table 2 shows Aurora achieves 37.2% utilization and consistently outperforms GraphCast (1.03%)."
    )
    assert "37.2%" in res["numbers"]
    assert "1.03%" in res["numbers"]
    assert any("Table 2" in r for r in res["references"])
    assert "consistently" in res["scope_cues"]
    assert res["has_strong_scope"] is True


def test_bm25_retrieval_selects_relevant_block():
    blocks = paper_loader.load_paper(ROOT / "data/examples/SYNTH_P01.json", "SYNTH_P01")
    selected, ranked = retrieval.retrieve_blocks("Method Z achieves 82.0% accuracy on Dataset A", blocks, limit=2)
    bids = [b["bid"] for b in selected]
    assert "b003" in bids
    assert ranked[0]["rank"] == 1


def test_validate_prediction_rejects_unknown_bid():
    blocks = [{"bid": "b001", "text": "hello"}]
    bad = {
        "verdict": "warranted",
        "confidence": 0.9,
        "predicted_eids": ["b999"],
        "issue_tags": [],
        "rationale_short": "test",
    }
    with pytest.raises(ValueError, match="Invalid predicted_eids"):
        validation.validate_prediction(bad, blocks)


def test_programmatic_self_check_detects_missing_numbers_and_overcitation():
    analysis = claim_analysis.analyze_claim("Method Z reaches 82.0% accuracy.")
    candidates = [
        {"bid": f"b00{i}", "text": "unrelated text"} for i in range(1, 8)
    ]
    pred = {
        "verdict": "warranted",
        "confidence": 0.9,
        "predicted_eids": [f"b00{i}" for i in range(1, 7)],
        "issue_tags": [],
        "rationale_short": "ok",
    }
    checks = self_check.run_programmatic_checks(pred, candidates, analysis)
    assert checks["number_coverage"] == 0.0
    assert checks["needs_reretrieval"] is True
    assert any("over_citation" in i for i in checks["issues"])


def test_agent_with_and_without_self_check():
    blocks = paper_loader.load_paper(ROOT / "data/examples/SYNTH_P01.json", "SYNTH_P01")
    calls = []

    def fake_call(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return {
                "verdict": "overclaimed",
                "confidence": 0.6,
                "predicted_eids": ["b003"],
                "issue_tags": ["unsupported_generalization"],
                "rationale_short": "Initial check.",
            }
        return {
            "verdict": "warranted",
            "confidence": 0.95,
            "predicted_eids": ["b003"],
            "issue_tags": [],
            "rationale_short": "Verified against Table 1.",
        }

    pred, trace = agent.predict("Method Z achieves 82.0% accuracy on Dataset A.", blocks, fake_call, enable_self_check=True)
    assert len(calls) == 2
    assert pred["verdict"] == "warranted"
    assert trace["changed_by_self_check"] is True
    assert "claim_analysis" in trace and "retrieval_scores" in trace

    calls.clear()
    pred_no_sc, trace_no_sc = agent.predict(
        "Method Z achieves 82.0% accuracy on Dataset A.", blocks, fake_call, enable_self_check=False
    )
    assert len(calls) == 1
    assert pred_no_sc["verdict"] == "overclaimed"
    assert trace_no_sc["self_check_enabled"] is False


def test_validate_all_three_team_papers_and_annotations():
    for paper_file in ("HAWK.json", "LADA_P01.json", "SLGWM_P03.json"):
        assert validate.validate_file("paper", ROOT / "data/papers" / paper_file, ROOT / "schemas") == []
    assert validate.validate_file("input", ROOT / "data/submission/inputs.jsonl", ROOT / "schemas", article_root=ROOT) == []
    assert (
        validate.validate_file(
            "annotation",
            ROOT / "data/submission/manual.jsonl",
            ROOT / "schemas",
            inputs_path=ROOT / "data/submission/inputs.jsonl",
            article_root=ROOT,
        )
        == []
    )
    assert (
        validate.validate_file(
            "review",
            ROOT / "data/submission/reviews.jsonl",
            ROOT / "schemas",
            inputs_path=ROOT / "data/submission/inputs.jsonl",
            article_root=ROOT,
        )
        == []
    )
    assert (
        validate.validate_file(
            "annotation",
            ROOT / "data/submission/final_annotations.jsonl",
            ROOT / "schemas",
            inputs_path=ROOT / "data/submission/inputs.jsonl",
            article_root=ROOT,
        )
        == []
    )


def test_score_predictions_and_recall_at_k():
    gold = [
        {"instance_id": "c1", "verdict": "warranted", "supporting_eids": ["b001", "b002"]},
        {"instance_id": "c2", "verdict": "overclaimed", "supporting_eids": ["b003"]},
    ]
    pred = [
        {"instance_id": "c1", "verdict": "warranted", "predicted_eids": ["b001"]},
        {"instance_id": "c2", "verdict": "warranted", "predicted_eids": ["b003"]},
    ]
    traces = [
        {"instance_id": "c1", "retrieval_scores": [{"bid": "b001"}, {"bid": "b002"}], "candidates": ["b001", "b002"]},
        {"instance_id": "c2", "retrieval_scores": [{"bid": "b003"}], "candidates": ["b003"]},
    ]
    res = score.score_predictions(gold, pred, traces)
    assert res["verdict_accuracy_fraction"] == "1/2"
    assert res["evidence_precision"] == 1.0
    assert res["evidence_recall"] == 0.75
    assert res["retrieval_recall_at_5"] == 1.0
