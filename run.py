#!/usr/bin/env python3
"""Unified CLI runner for SciAudit baseline and multi-stage agent."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import agent, baseline
from src.model_client import make_client
from src.paper_loader import load_paper


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def run(
    method: str,
    rows: list[dict],
    article_root: Path,
    call,
    enable_self_check: bool = True,
    retriever_method: str = "bm25",
    limit: int = 12,
):
    predictions, traces, baseline_meta, papers = [], [], [], {}
    seen = set()
    for row in rows:
        instance_id = row["instance_id"]
        if instance_id in seen:
            raise ValueError(f"Duplicate instance ID: {instance_id}")
        seen.add(instance_id)
        key = (row["paper_id"], row["article_path"])
        if key not in papers:
            papers[key] = load_paper(article_root / key[1], key[0])
        claim = row["claim"]["text"]
        location = row["claim"].get("source_location")
        if location:
            claim = f"{claim}\nOrigin of the claim: {location}"
        try:
            if method == "baseline":
                res = baseline.predict(claim, papers[key], call)
                if isinstance(res, tuple):
                    prediction, meta = res
                    baseline_meta.append({"instance_id": instance_id, **meta})
                else:
                    prediction = res
            else:
                prediction, trace = agent.predict(
                    claim,
                    papers[key],
                    call,
                    enable_self_check=enable_self_check,
                    limit=limit,
                    retriever_method=retriever_method,
                )
                traces.append({"instance_id": instance_id, **trace})
            predictions.append({"instance_id": instance_id, **prediction})
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"{instance_id}: {exc}") from exc
    return predictions, traces, baseline_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--article-root", type=Path, default=Path("."))
    parser.add_argument("--logs", type=Path, default=Path("logs/agent_trace.jsonl"))
    parser.add_argument("--config-log", type=Path, default=None)
    parser.add_argument("--retriever", choices=("bm25", "hybrid", "tfidf"), default="bm25")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--no-self-check", action="store_true", help="Disable self-check stage for ablation")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    if not rows:
        parser.error("Input JSONL contains no claims")

    client = make_client()
    t0 = time.perf_counter()
    predictions, traces, baseline_meta = run(
        args.method,
        rows,
        args.article_root,
        client,
        enable_self_check=not args.no_self_check,
        retriever_method=args.retriever,
        limit=args.limit,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    write_jsonl(args.output, predictions)
    if args.method == "agent":
        write_jsonl(args.logs, traces)

    config_path = args.config_log or Path(f"logs/run_config_{args.method}.json")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_data = {
        "method": args.method,
        "input": str(args.input),
        "output": str(args.output),
        "n_claims": len(predictions),
        "retriever": args.retriever if args.method == "agent" else "baseline_budget",
        "limit": args.limit,
        "enable_self_check": not args.no_self_check if args.method == "agent" else False,
        "elapsed_seconds": elapsed,
        "client_stats": getattr(client, "stats", {}),
        "baseline_context_coverage": baseline_meta if args.method == "baseline" else [],
    }
    config_path.write_text(json.dumps(config_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(predictions)} predictions to {args.output} in {elapsed}s (calls={config_data['client_stats'].get('llm_calls', '?')})")


if __name__ == "__main__":
    main()
