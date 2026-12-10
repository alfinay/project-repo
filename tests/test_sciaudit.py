"""Unit tests for SciAudit pipeline, validation, and scoring scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import agent, baseline, paper_loader, retrieval, validation
import score
import validate


def test_load_paper_and_render():
    blocks = paper_loader.load_paper(ROOT / "data/examples/SYNTH_P01.json", "SYNTH_P01")
    assert len(blocks) >= 3
    rendered = paper_loader.render_blocks(blocks)
    assert "[b001," in rendered


def test_retrieval_selects_relevant_block():
    blocks = paper_loader.load_paper(ROOT / "data/examples/SYNTH_P01.json", "SYNTH_P01")
    selected = retrieval.select_blocks("Method Z achieves 82.0% accuracy on Dataset A", blocks, limit=2)
    bids = [b["bid"] for b in selected]
    assert "b003" in bids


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

    calls.clear()
    pred_no_sc, trace_no_sc = agent.predict(
        "Method Z achieves 82.0% accuracy on Dataset A.", blocks, fake_call, enable_self_check=False
    )
    assert len(calls) == 1
    assert pred_no_sc["verdict"] == "overclaimed"
    assert trace_no_sc["self_check_enabled"] is False


def test_validate_scripts_on_submission_data():
    errs_paper = validate.validate_file("paper", ROOT / "data/papers/LADA_P01.json", ROOT / "schemas")
    assert errs_paper == []
    errs_in = validate.validate_file("input", ROOT / "data/submission/inputs.jsonl", ROOT / "schemas", article_root=ROOT)
    assert errs_in == []
    errs_man = validate.validate_file(
        "annotation",
        ROOT / "data/submission/manual.jsonl",
        ROOT / "schemas",
        inputs_path=ROOT / "data/submission/inputs.jsonl",
        article_root=ROOT,
    )
    assert errs_man == []


def test_score_predictions_metrics():
    gold = [
        {"instance_id": "c1", "verdict": "warranted", "supporting_eids": ["b001", "b002"]},
        {"instance_id": "c2", "verdict": "overclaimed", "supporting_eids": ["b003"]},
    ]
    pred = [
        {"instance_id": "c1", "verdict": "warranted", "predicted_eids": ["b001"]},
        {"instance_id": "c2", "verdict": "warranted", "predicted_eids": ["b003"]},
    ]
    res = score.score_predictions(gold, pred)
    assert res["verdict_accuracy_fraction"] == "1/2"
    assert res["evidence_precision"] == 1.0
    assert res["evidence_recall"] == 0.75
