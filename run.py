import argparse
import json
from pathlib import Path

from src import agent, baseline
from src.model_client import make_client
from src.paper_loader import load_paper


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def run(method, rows, article_root, call, enable_self_check=True):
    predictions, traces, papers = [], [], {}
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
                prediction = baseline.predict(claim, papers[key], call)
            else:
                prediction, trace = agent.predict(claim, papers[key], call, enable_self_check=enable_self_check)
                traces.append({"instance_id": instance_id, **trace})
            predictions.append({"instance_id": instance_id, **prediction})
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"{instance_id}: {exc}") from exc
    return predictions, traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--article-root", type=Path, default=Path("."))
    parser.add_argument("--logs", type=Path, default=Path("logs/agent_trace.jsonl"))
    parser.add_argument("--no-self-check", action="store_true", help="Disable self-check stage for ablation")
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    if not rows:
        parser.error("Input JSONL contains no claims")
    predictions, traces = run(args.method, rows, args.article_root, make_client(), enable_self_check=not args.no_self_check)
    write_jsonl(args.output, predictions)
    if args.method == "agent":
        write_jsonl(args.logs, traces)
    print(f"Saved {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
