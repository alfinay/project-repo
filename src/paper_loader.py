import json
from pathlib import Path


def load_paper(path, expected_id):
    paper = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    blocks = paper["blocks"]
    if paper["paper_id"] != expected_id or not blocks:
        raise ValueError(f"Wrong paper ID or empty article: {path}")
    if len({block["bid"] for block in blocks}) != len(blocks):
        raise ValueError(f"Duplicate block IDs: {path}")
    return blocks


def render_blocks(blocks):
    return "\n\n".join(
        f"[{block['bid']}, page {block.get('page', '?')}]\n{block['text']}"
        for block in blocks
    )
