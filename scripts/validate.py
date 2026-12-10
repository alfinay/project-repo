#!/usr/bin/env python3
"""Validate SciAudit JSON / JSONL files against schemas and paper block IDs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


SCHEMA_MAP = {
    "paper": "paper.schema.json",
    "input": "claim_input.schema.json",
    "prediction": "prediction.schema.json",
    "annotation": "student_annotation.schema.json",
    "review": "review.schema.json",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def load_paper_bids(article_path: Path, expected_paper_id: str | None = None) -> set[str]:
    paper = load_json(article_path)
    if expected_paper_id is not None and paper.get("paper_id") != expected_paper_id:
        raise ValueError(
            f"Paper ID mismatch in {article_path}: expected {expected_paper_id!r}, got {paper.get('paper_id')!r}"
        )
    bids = [b["bid"] for b in paper.get("blocks", [])]
    if len(bids) != len(set(bids)):
        raise ValueError(f"Duplicate bid found in {article_path}")
    return set(bids)


def build_input_index(inputs_path: Path, article_root: Path) -> dict[str, set[str]]:
    rows = load_jsonl(inputs_path)
    paper_cache: dict[tuple[str, str], set[str]] = {}
    instance_bids: dict[str, set[str]] = {}
    for row in rows:
        iid = row["instance_id"]
        if iid in instance_bids:
            raise ValueError(f"Duplicate instance_id in {inputs_path}: {iid}")
        key = (row["paper_id"], row["article_path"])
        if key not in paper_cache:
            paper_cache[key] = load_paper_bids(article_root / row["article_path"], row["paper_id"])
        instance_bids[iid] = paper_cache[key]
    return instance_bids


def validate_file(
    kind: str,
    path: Path,
    schemas_dir: Path,
    inputs_path: Path | None = None,
    article_root: Path = Path("."),
) -> list[str]:
    errors: list[str] = []
    schema = load_json(schemas_dir / SCHEMA_MAP[kind])
    validator = Draft202012Validator(schema)

    if kind == "paper":
        data = load_json(path)
        for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
            errors.append(f"{path}: {list(err.path)}: {err.message}")
        bids = [b.get("bid") for b in data.get("blocks", []) if isinstance(b, dict)]
        if len(bids) != len(set(bids)):
            errors.append(f"{path}: duplicate block IDs (bid) detected")
        return errors

    rows = load_jsonl(path)
    if not rows:
        errors.append(f"{path}: file contains no JSONL records")
        return errors

    instance_bids: dict[str, set[str]] | None = None
    if inputs_path is not None:
        instance_bids = build_input_index(inputs_path, article_root)

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        for err in sorted(validator.iter_errors(row), key=lambda e: list(e.path)):
            errors.append(f"{path}:{idx}: {list(err.path)}: {err.message}")

        iid = row.get("instance_id")
        if iid in seen_ids:
            errors.append(f"{path}:{idx}: duplicate instance_id {iid!r}")
        if isinstance(iid, str):
            seen_ids.add(iid)

        if kind == "input":
            article_file = article_root / row["article_path"]
            if not article_file.exists():
                errors.append(f"{path}:{idx}: article_path not found: {article_file}")
            else:
                try:
                    load_paper_bids(article_file, row["paper_id"])
                except Exception as exc:
                    errors.append(f"{path}:{idx}: {exc}")

        if kind in ("prediction", "annotation") and instance_bids is not None:
            if iid not in instance_bids:
                errors.append(f"{path}:{idx}: instance_id {iid!r} not found in {inputs_path}")
            else:
                field = "predicted_eids" if kind == "prediction" else "supporting_eids"
                bad_bids = [b for b in row.get(field, []) if b not in instance_bids[iid]]
                if bad_bids:
                    errors.append(
                        f"{path}:{idx} ({iid}): unknown bid(s) in {field}: {bad_bids}"
                    )

        if kind == "review":
            if row.get("author_id") == row.get("reviewer_id"):
                errors.append(f"{path}:{idx} ({iid}): reviewer_id must differ from author_id")
            if instance_bids is not None and iid not in instance_bids:
                errors.append(f"{path}:{idx}: instance_id {iid!r} not found in {inputs_path}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SciAudit artifacts.")
    parser.add_argument("--kind", choices=tuple(SCHEMA_MAP), required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument("--article-root", type=Path, default=Path("."))
    parser.add_argument("--schemas-dir", type=Path, default=Path("schemas"))
    args = parser.parse_args()

    errors = validate_file(
        kind=args.kind,
        path=args.path,
        schemas_dir=args.schemas_dir,
        inputs_path=args.inputs,
        article_root=args.article_root,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {args.path} ({args.kind})")


if __name__ == "__main__":
    main()
