"""Stage 2: Evidence retrieval across all blocks of a scientific paper (TF-IDF, BM25, Hybrid)."""

from __future__ import annotations

from collections import Counter
import json
import math
import os
import re
from urllib.error import URLError
from urllib.request import Request, urlopen


TOKEN_RE = re.compile(r"[^\W_]+")
_EMBED_CACHE: dict[tuple[str, str], list[float]] = {}


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def _block_searchable_text(block: dict) -> str:
    parts = [block.get("text", "")]
    if block.get("label"):
        parts.append(str(block["label"]))
    if block.get("section"):
        parts.append(str(block["section"]))
    return " ".join(parts)


def _tfidf_scores(query: str, blocks: list[dict]) -> list[float]:
    terms = set(_tokens(query))
    documents = [Counter(_tokens(block["text"])) for block in blocks]
    frequencies = Counter(term for doc in documents for term in terms if term in doc)
    weights = {term: math.log((len(blocks) + 1) / (count + 1)) + 1 for term, count in frequencies.items()}
    return [
        sum(weights.get(term, 0.0) * math.log1p(documents[i][term]) for term in terms)
        for i in range(len(blocks))
    ]


def _bm25_scores(query: str, blocks: list[dict], analysis: dict | None = None, k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_tokens = _tokens(query)
    if analysis:
        for ref in analysis.get("references", []):
            q_tokens.extend(_tokens(ref))
    q_counts = Counter(q_tokens)

    docs = [_tokens(_block_searchable_text(blk)) for blk in blocks]
    n_docs = max(len(docs), 1)
    avgdl = sum(len(d) for d in docs) / n_docs or 1.0

    df: Counter[str] = Counter()
    doc_counters = [Counter(d) for d in docs]
    for dc in doc_counters:
        for term in q_counts:
            if dc[term] > 0:
                df[term] += 1

    numbers = analysis.get("numbers", []) if analysis else []
    wants_table_or_fig = bool(numbers) or bool(analysis and analysis.get("references"))

    scores = []
    for idx, dc in enumerate(doc_counters):
        dl = len(docs[idx])
        score = 0.0
        for term, qtf in q_counts.items():
            tf = dc[term]
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (tf * (k1 + 1.0) / denom) * (1.0 + 0.2 * min(qtf - 1, 2))

        # Exact numeric and structural boost
        raw_text = blocks[idx]["text"]
        if numbers:
            num_hits = sum(1 for num in numbers if num in raw_text or num.rstrip("%") in raw_text)
            score += 1.25 * num_hits
        if wants_table_or_fig and blocks[idx].get("kind") in ("table", "caption"):
            score += 0.65
        scores.append(score)
    return scores


def _ollama_embed(texts: list[str], embed_model: str, base_url: str) -> list[list[float]] | None:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    url = f"{root}/api/embed"
    payload = {"model": embed_model, "input": texts}
    req = Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=60) as resp:
            data = json.load(resp)
            return data.get("embeddings")
    except (URLError, OSError, ValueError):
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _dense_scores(query: str, blocks: list[dict], embed_model: str, base_url: str) -> list[float] | None:
    missing_idx = []
    missing_texts = []
    for i, blk in enumerate(blocks):
        key = (embed_model, blk["text"][:800])
        if key not in _EMBED_CACHE:
            missing_idx.append(i)
            missing_texts.append(blk["text"][:800])

    if missing_texts:
        # Embed in batches of 64
        for start in range(0, len(missing_texts), 64):
            batch = missing_texts[start : start + 64]
            embs = _ollama_embed(batch, embed_model, base_url)
            if not embs or len(embs) != len(batch):
                return None
            for offset, emb in enumerate(embs):
                text_key = batch[offset]
                _EMBED_CACHE[(embed_model, text_key)] = emb

    q_embs = _ollama_embed([query], embed_model, base_url)
    if not q_embs:
        return None
    q_vec = q_embs[0]
    return [_cosine(q_vec, _EMBED_CACHE[(embed_model, blk["text"][:800])]) for blk in blocks]


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo <= 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def retrieve_blocks(
    query: str,
    blocks: list[dict],
    limit: int = 12,
    method: str = "bm25",
    analysis: dict | None = None,
    exclude_bids: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Rank blocks and return (selected_blocks_in_doc_order, ranked_score_entries)."""
    exclude = exclude_bids or set()
    if method == "tfidf":
        scores = _tfidf_scores(query, blocks)
    else:
        bm25 = _bm25_scores(query, blocks, analysis=analysis)
        if method == "hybrid":
            embed_model = os.environ.get("SCIAUDIT_EMBED_MODEL", "nomic-embed-text")
            base_url = os.environ.get("SCIAUDIT_BASE_URL", "http://localhost:11434/v1")
            dense = _dense_scores(query, blocks, embed_model, base_url)
            if dense is not None:
                n_bm25 = _normalize(bm25)
                n_dense = _normalize(dense)
                scores = [0.65 * a + 0.35 * b for a, b in zip(n_bm25, n_dense)]
            else:
                scores = bm25
        else:
            scores = bm25

    eligible = [i for i in range(len(blocks)) if blocks[i]["bid"] not in exclude]
    ranked = sorted(eligible, key=lambda idx: (-scores[idx], idx))
    top_indices = ranked[:limit]

    # Expand adjacent table body block if a table caption was selected and room remains
    selected_set = set(top_indices)
    for idx in list(top_indices):
        if blocks[idx].get("kind") == "table" and idx + 1 < len(blocks):
            nxt = idx + 1
            if blocks[nxt]["bid"] not in exclude and nxt not in selected_set and len(selected_set) < limit + 2:
                selected_set.add(nxt)

    ranked_log = [
        {"bid": blocks[idx]["bid"], "rank": rank + 1, "score": round(scores[idx], 4), "page": blocks[idx].get("page")}
        for rank, idx in enumerate(ranked[: max(limit, 15)])
    ]
    selected_blocks = [blocks[idx] for idx in sorted(selected_set)]
    return selected_blocks, ranked_log


def select_blocks(query: str, blocks: list[dict], limit: int = 12) -> list[dict]:
    """Backward-compatible helper returning top-k blocks in document order."""
    selected, _ = retrieve_blocks(query, blocks, limit=limit, method="bm25")
    return selected
