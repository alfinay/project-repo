#!/usr/bin/env python3
"""Convert a scientific paper PDF into the SciAudit structured JSON format."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


SECTION_RE = re.compile(
    r"^(?:ABSTRACT|REFERENCES|ACKNOWLEDGMENTS?|REPRODUCIBILITY STATEMENT|ETHICS STATEMENT|AI USE STATEMENT|"
    r"\d+(?:\.\d+)*\s+[A-Z][A-Z0-9\s\-:,()]+|"
    r"[A-Z](?:\.\d+)?\s+[A-Z][A-Z0-9\s\-:,()]+)$"
)
TABLE_CAPTION_RE = re.compile(r"^(Table\s+\d+)\s*[:.]\s*(.*)$", re.IGNORECASE | re.DOTALL)
FIG_CAPTION_RE = re.compile(r"^(Figure\s+\d+|Fig\.\s*\d+)\s*[:.]\s*(.*)$", re.IGNORECASE | re.DOTALL)
ALG_RE = re.compile(r"^(Algorithm\s+\d+)\b(.*)$", re.IGNORECASE | re.DOTALL)


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Fix soft hyphen line breaks
    text = re.sub(r"-\n([a-z])", r"\1", text)
    # Remove isolated ICLR 3-digit or 4-digit line numbers on their own line
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if s.startswith("Under review as a conference paper at ICLR"):
            continue
        lines.append(s)
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_page_number_block(text: str, page_num: int) -> bool:
    return text == str(page_num)


def is_line_number_column(rect: tuple[float, float, float, float], page_width: float, text: str) -> bool:
    x0, _, x1, _ = rect
    if x1 < page_width * 0.22 and re.fullmatch(r"(?:\d{3,4}\s*)+", text):
        return True
    return False


def extract_paper(
    pdf_path: Path,
    paper_id: str,
    title: str,
    source_meta: dict | None = None,
    max_pages: int | None = None,
) -> dict:
    doc = fitz.open(pdf_path)
    blocks: list[dict] = []
    current_section = "Front Matter"
    bid_counter = 1

    total_pages = len(doc) if max_pages is None else min(len(doc), max_pages)

    for page_idx in range(total_pages):
        page = doc[page_idx]
        page_num = page_idx + 1
        page_width = page.rect.width

        raw_blocks = page.get_text("blocks")
        # Sort top-to-bottom, left-to-right
        raw_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

        pending_paragraph: list[str] = []

        def flush_paragraph():
            nonlocal bid_counter
            if not pending_paragraph:
                return
            merged = re.sub(r"\s+", " ", " ".join(pending_paragraph)).strip()
            pending_paragraph.clear()
            if len(merged) < 15:
                return
            blocks.append(
                {
                    "bid": f"b{bid_counter:03d}",
                    "kind": "text",
                    "section": current_section,
                    "page": page_num,
                    "text": merged,
                }
            )
            bid_counter += 1

        for b in raw_blocks:
            x0, y0, x1, y1, raw_text, _, block_type = b
            if block_type != 0:
                continue
            if is_line_number_column((x0, y0, x1, y1), page_width, raw_text.strip()):
                continue
            cleaned = clean_text(raw_text)
            if not cleaned or is_page_number_block(cleaned, page_num):
                continue

            # Detect section headings
            if len(cleaned) <= 110 and SECTION_RE.match(cleaned):
                flush_paragraph()
                current_section = cleaned
                continue

            # Detect Table captions / tables
            m_tab = TABLE_CAPTION_RE.match(cleaned)
            if m_tab:
                flush_paragraph()
                blocks.append(
                    {
                        "bid": f"b{bid_counter:03d}",
                        "kind": "table",
                        "section": current_section,
                        "page": page_num,
                        "label": m_tab.group(1),
                        "text": cleaned,
                    }
                )
                bid_counter += 1
                continue

            # Detect Figure captions
            m_fig = FIG_CAPTION_RE.match(cleaned)
            if m_fig:
                flush_paragraph()
                blocks.append(
                    {
                        "bid": f"b{bid_counter:03d}",
                        "kind": "caption",
                        "section": current_section,
                        "page": page_num,
                        "label": m_fig.group(1),
                        "text": cleaned,
                    }
                )
                bid_counter += 1
                continue

            # Detect Algorithm blocks
            m_alg = ALG_RE.match(cleaned)
            if m_alg and len(cleaned) > 40:
                flush_paragraph()
                blocks.append(
                    {
                        "bid": f"b{bid_counter:03d}",
                        "kind": "other",
                        "section": current_section,
                        "page": page_num,
                        "label": m_alg.group(1),
                        "text": cleaned,
                    }
                )
                bid_counter += 1
                continue

            # Heuristic: merge very short fragments with next block, otherwise emit cleanly
            if len(cleaned) < 120 and pending_paragraph:
                pending_paragraph.append(cleaned)
            elif len(cleaned) < 120:
                pending_paragraph.append(cleaned)
            else:
                if pending_paragraph and sum(len(p) for p in pending_paragraph) > 250:
                    flush_paragraph()
                pending_paragraph.append(cleaned)
                if sum(len(p) for p in pending_paragraph) >= 300:
                    flush_paragraph()

        flush_paragraph()

    paper: dict = {
        "paper_id": paper_id,
        "title": title,
        "blocks": blocks,
    }
    if source_meta:
        paper["source"] = source_meta
    return paper


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF to SciAudit paper JSON.")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="")
    parser.add_argument("--year", type=int, default=2027)
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()

    source_meta: dict = {"authors": ["Anonymous authors"], "year": args.year}
    if args.url:
        source_meta["url"] = args.url

    paper = extract_paper(
        pdf_path=args.pdf,
        paper_id=args.paper_id,
        title=args.title,
        source_meta=source_meta,
        max_pages=args.max_pages,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(paper['blocks'])} blocks to {args.output}")


if __name__ == "__main__":
    main()
