"""Stage 1: Deterministic claim analysis for scientific claim verification."""

from __future__ import annotations

import re

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "all", "its", "their",
    "than", "more", "most", "less", "into", "over", "under", "across", "among",
    "between", "when", "where", "which", "while", "using", "used", "based",
    "show", "shows", "shown", "also", "only", "both", "each", "other", "same",
}

SCOPE_CUES = (
    "never", "always", "consistently", "every", "all", "strictly",
    "highest", "lowest", "best", "worst", "outperform", "outperforms",
    "universal", "any", "at all", "in all", "without",
)

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z0-9])")
REF_RE = re.compile(
    r"\b(?:Table|Figure|Fig\.?|Section|Sec\.?|Appendix|Algorithm|Corollary|Theorem|Proposition|Level[- ]?)\s*[A-Za-z0-9.]+\b",
    re.IGNORECASE,
)


def analyze_claim(claim_text: str) -> dict:
    """Extract verifiable numbers, structural references, scope cues, and key terms."""
    numbers = []
    for m in NUMBER_RE.findall(claim_text):
        cleaned = m.replace(",", ".")
        if cleaned not in numbers:
            numbers.append(cleaned)

    references = []
    for m in REF_RE.findall(claim_text):
        norm = re.sub(r"\s+", " ", m.strip())
        if norm not in references:
            references.append(norm)

    low = claim_text.casefold()
    scope_cues = [cue for cue in SCOPE_CUES if re.search(rf"\b{re.escape(cue)}\b", low)]

    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]*", low)
    key_terms = []
    for tok in raw_tokens:
        if len(tok) >= 3 and tok not in STOPWORDS and tok not in key_terms:
            key_terms.append(tok)

    return {
        "numbers": numbers,
        "references": references,
        "scope_cues": scope_cues,
        "key_terms": key_terms[:20],
        "has_strong_scope": bool(scope_cues),
    }
