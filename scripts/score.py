#!/usr/bin/env python3
"""Compute evidence retrieval (P/R/F1, Recall@k), verdict, per-paper, human-correction, and robustness metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from validate import load_jsonl


VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")


def compute_evidence_metrics(gold_eids: set[str], pred_eids: set[str]) -> tuple[float, float, float, bool]:
    if not gold_eids and not pred_eids:
        return 1.0, 1.0, 1.0, True
    if not gold_eids or not pred_eids:
        return 0.0, 0.0, 0.0, False
    inter = len(gold_eids & pred_eids)
    prec = inter / len(pred_eids)
    rec = inter / len(gold_eids)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return prec, rec, f1, gold_eids == pred_eids


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def score_predictions(gold_rows: list[dict], pred_rows: list[dict], trace_rows: list[dict] | None = None) -> dict:
    gold_by_id = {r["instance_id"]: r for r in gold_rows}
    pred_by_id = {r["instance_id"]: r for r in pred_rows}
    trace_by_id = {r["instance_id"]: r for r in (trace_rows or [])}
    common_ids = [r["instance_id"] for r in gold_rows if r["instance_id"] in pred_by_id]
    if not common_ids:
        raise ValueError("No overlapping instance_ids between gold and predictions")

    y_true, y_pred = [], []
    precs, recs, f1s = [], [], []
    exact_eids = 0
    errors_by_class = Counter()
    confusion = {v: {u: 0 for u in VERDICTS} for v in VERDICTS}
    mismatches = []

    recall_at_5_vals, recall_at_12_vals = [], []
    self_check_changed = 0
    self_check_verdict_fixed = 0
    self_check_verdict_broken = 0

    for iid in common_ids:
        g = gold_by_id[iid]
        p = pred_by_id[iid]
        gv = g["verdict"]
        pv = p["verdict"]
        y_true.append(gv)
        y_pred.append(pv)
        confusion[gv][pv] += 1
        if gv != pv:
            errors_by_class[f"{gv}->{pv}"] += 1

        g_eids = set(g.get("supporting_eids", g.get("predicted_eids", [])))
        p_eids = set(p.get("predicted_eids", p.get("supporting_eids", [])))
        pr, rc, f1, exact = compute_evidence_metrics(g_eids, p_eids)
        precs.append(pr)
        recs.append(rc)
        f1s.append(f1)
        exact_eids += int(exact)

        if iid in trace_by_id:
            tr = trace_by_id[iid]
            ranked = [x["bid"] for x in tr.get("retrieval_scores", [])]
            cands = tr.get("candidates", [])
            if g_eids:
                top5 = set(ranked[:5]) if ranked else set(cands[:5])
                top12 = set(ranked[:12]) if ranked else set(cands[:12])
                recall_at_5_vals.append(len(g_eids & top5) / len(g_eids))
                recall_at_12_vals.append(len(g_eids & top12) / len(g_eids))
            if tr.get("changed_by_self_check"):
                self_check_changed += 1
            init_v = tr.get("initial", {}).get("verdict")
            fin_v = tr.get("final", {}).get("verdict")
            if init_v and fin_v and init_v != fin_v:
                if fin_v == gv and init_v != gv:
                    self_check_verdict_fixed += 1
                elif init_v == gv and fin_v != gv:
                    self_check_verdict_broken += 1

        if gv != pv or not exact:
            mismatches.append(
                {
                    "instance_id": iid,
                    "gold_verdict": gv,
                    "pred_verdict": pv,
                    "gold_eids": sorted(g_eids),
                    "pred_eids": sorted(p_eids),
                    "evidence_f1": round(f1, 4),
                }
            )

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    n = len(common_ids)
    out = {
        "n": n,
        "verdict_correct": correct,
        "verdict_accuracy": round(correct / n, 4),
        "verdict_accuracy_fraction": f"{correct}/{n}",
        "verdict_macro_f1": round(macro_f1(y_true, y_pred), 4),
        "errors_by_class": dict(errors_by_class),
        "confusion_matrix": confusion,
        "evidence_precision": round(sum(precs) / n, 4),
        "evidence_recall": round(sum(recs) / n, 4),
        "evidence_f1": round(sum(f1s) / n, 4),
        "evidence_exact_match": f"{exact_eids}/{n}",
        "mismatches": mismatches,
    }
    if recall_at_12_vals:
        out["retrieval_recall_at_5"] = round(sum(recall_at_5_vals) / len(recall_at_5_vals), 4)
        out["retrieval_recall_at_12"] = round(sum(recall_at_12_vals) / len(recall_at_12_vals), 4)
        out["self_check_stats"] = {
            "changed_total": f"{self_check_changed}/{n}",
            "verdicts_fixed": self_check_verdict_fixed,
            "verdicts_broken": self_check_verdict_broken,
        }
    return out


def score_by_paper(gold_rows: list[dict], pred_rows: list[dict], inputs_rows: list[dict], trace_rows: list[dict] | None = None) -> dict:
    paper_of = {r["instance_id"]: r["paper_id"] for r in inputs_rows}
    papers = sorted(set(paper_of.values()))
    result = {}
    for pid in papers:
        g_sub = [r for r in gold_rows if paper_of.get(r["instance_id"]) == pid]
        p_sub = [r for r in pred_rows if paper_of.get(r["instance_id"]) == pid]
        t_sub = [r for r in (trace_rows or []) if paper_of.get(r["instance_id"]) == pid] or None
        if g_sub and p_sub:
            s = score_predictions(g_sub, p_sub, t_sub)
            s.pop("mismatches", None)
            s.pop("confusion_matrix", None)
            result[pid] = s
    return result


def score_human_corrections(corrected_rows: list[dict]) -> dict:
    n = len(corrected_rows)
    changed_total = sum(1 for r in corrected_rows if r.get("changes_from_raw"))
    verdict_changed = sum(
        1 for r in corrected_rows if any("verdict" in c.lower() for c in r.get("changes_from_raw", []))
    )
    eids_changed = sum(
        1 for r in corrected_rows if any("eid" in c.lower() or "bid" in c.lower() for c in r.get("changes_from_raw", []))
    )
    minutes = [r["human_minutes"] for r in corrected_rows if isinstance(r.get("human_minutes"), (int, float))]
    return {
        "n": n,
        "records_edited": f"{changed_total}/{n}",
        "verdicts_edited": f"{verdict_changed}/{n}",
        "evidence_edited": f"{eids_changed}/{n}",
        "avg_human_minutes": round(sum(minutes) / len(minutes), 2) if minutes else 0.0,
        "total_human_minutes": round(sum(minutes), 2),
    }


def score_robustness(
    gold_rows: list[dict],
    base_pred_rows: list[dict],
    manifest_rows: list[dict],
    variant_pred_rows: list[dict],
) -> dict:
    gold = {r["instance_id"]: r for r in gold_rows}
    base = {r["instance_id"]: r for r in base_pred_rows}
    var = {r["instance_id"]: r for r in variant_pred_rows}

    by_transform: dict[str, list[dict]] = {}
    for m in manifest_rows:
        by_transform.setdefault(m["transformation"], []).append(m)

    summary = {}
    for transform, items in by_transform.items():
        n = len(items)
        same_verdict = 0
        same_eids = 0
        base_ok = 0
        var_ok = 0
        changed_cases = []
        for m in items:
            sid = m["source_instance_id"]
            vid = m["variant_instance_id"]
            b = base[sid]
            v = var[vid]
            g = gold[sid]
            sv = b["verdict"] == v["verdict"]
            se = set(b["predicted_eids"]) == set(v["predicted_eids"])
            same_verdict += int(sv)
            same_eids += int(se)
            base_ok += int(b["verdict"] == g["verdict"])
            var_ok += int(v["verdict"] == g["verdict"])
            if not sv or not se:
                changed_cases.append(
                    {
                        "source_instance_id": sid,
                        "variant_instance_id": vid,
                        "gold_verdict": g["verdict"],
                        "base_verdict": b["verdict"],
                        "variant_verdict": v["verdict"],
                        "base_eids": b["predicted_eids"],
                        "variant_eids": v["predicted_eids"],
                    }
                )
        summary[transform] = {
            "n": n,
            "verdict_stability": f"{same_verdict}/{n} ({same_verdict/n:.1%})",
            "evidence_stability": f"{same_eids}/{n} ({same_eids/n:.1%})",
            "accuracy_before": f"{base_ok}/{n} ({base_ok/n:.1%})",
            "accuracy_after": f"{var_ok}/{n} ({var_ok/n:.1%})",
            "changed_cases": changed_cases,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SciAudit predictions and robustness.")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument("--trace", type=Path, default=None)
    parser.add_argument("--corrected", type=Path, default=None)
    parser.add_argument("--robustness-manifest", type=Path, default=None)
    parser.add_argument("--robustness-pred", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    gold_rows = load_jsonl(args.gold)
    pred_rows = load_jsonl(args.pred)
    trace_rows = load_jsonl(args.trace) if args.trace else None
    result: dict = {"predictions": score_predictions(gold_rows, pred_rows, trace_rows)}

    if args.inputs is not None:
        result["by_paper"] = score_by_paper(gold_rows, pred_rows, load_jsonl(args.inputs), trace_rows)

    if args.corrected is not None:
        result["human_corrections"] = score_human_corrections(load_jsonl(args.corrected))

    if args.robustness_manifest is not None and args.robustness_pred is not None:
        result["robustness"] = score_robustness(
            gold_rows,
            pred_rows,
            load_jsonl(args.robustness_manifest),
            load_jsonl(args.robustness_pred),
        )

    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
