#!/usr/bin/env python3
"""Check completeness and cross-file consistency of a SciAudit submission directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from validate import load_jsonl, validate_file


REQUIRED_FILES = [
    ("paper_sources.jsonl", None),
    ("inputs.jsonl", "input"),
    ("manual.jsonl", "annotation"),
    ("llm_raw.jsonl", "prediction"),
    ("llm_corrected.jsonl", "annotation"),
    ("agent_raw.jsonl", "prediction"),
    ("agent_corrected.jsonl", "annotation"),
    ("reviews.jsonl", "review"),
    ("final_annotations.jsonl", "annotation"),
]

EXPECTED_METHOD = {
    "manual.jsonl": "manual",
    "llm_corrected.jsonl": "llm_corrected",
    "agent_corrected.jsonl": "agent_corrected",
    "final_annotations.jsonl": "final",
}


def check_submission(data_dir: Path, article_root: Path = Path("."), schemas_dir: Path = Path("schemas")) -> list[str]:
    errors: list[str] = []
    inputs_path = data_dir / "inputs.jsonl"

    for fname, _ in REQUIRED_FILES:
        fpath = data_dir / fname
        if not fpath.exists():
            errors.append(f"Missing required file: {fpath}")
        elif fpath.stat().st_size == 0:
            errors.append(f"Empty required file: {fpath}")

    if errors:
        return errors

    # Validate inputs first
    errors.extend(validate_file("input", inputs_path, schemas_dir, article_root=article_root))
    input_rows = load_jsonl(inputs_path)
    expected_ids = {r["instance_id"] for r in input_rows}
    expected_papers = {r["paper_id"] for r in input_rows}

    # Check paper_sources.jsonl
    sources = load_jsonl(data_dir / "paper_sources.jsonl")
    source_ids = {s.get("paper_id") for s in sources}
    missing_sources = expected_papers - source_ids
    if missing_sources:
        errors.append(f"paper_sources.jsonl missing paper_id(s): {sorted(missing_sources)}")

    # Validate every other file
    for fname, kind in REQUIRED_FILES:
        if kind is None or fname == "inputs.jsonl":
            continue
        fpath = data_dir / fname
        errors.extend(validate_file(kind, fpath, schemas_dir, inputs_path=inputs_path, article_root=article_root))
        rows = load_jsonl(fpath)
        ids = {r["instance_id"] for r in rows}
        if ids != expected_ids:
            missing = sorted(expected_ids - ids)
            extra = sorted(ids - expected_ids)
            errors.append(f"{fname}: instance_id mismatch (missing={missing}, extra={extra})")

        if fname in EXPECTED_METHOD:
            want = EXPECTED_METHOD[fname]
            for row in rows:
                if row.get("method") != want:
                    errors.append(f"{fname} ({row['instance_id']}): expected method={want!r}, got {row.get('method')!r}")

        if fname == "final_annotations.jsonl":
            for row in rows:
                if row.get("review_status") not in ("agreed", "resolved"):
                    errors.append(
                        f"{fname} ({row['instance_id']}): final review_status must be agreed/resolved, got {row.get('review_status')!r}"
                    )
                if not row.get("reviewer_id") or row.get("reviewer_id") == row.get("annotator_id"):
                    errors.append(
                        f"{fname} ({row['instance_id']}): final reviewer_id must be a different teammate"
                    )

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Check completeness of data/submission.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--article-root", type=Path, default=Path("."))
    parser.add_argument("--schemas-dir", type=Path, default=Path("schemas"))
    args = parser.parse_args()

    errors = check_submission(args.data_dir, args.article_root, args.schemas_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: submission directory {args.data_dir} passed all checks.")


if __name__ == "__main__":
    main()
