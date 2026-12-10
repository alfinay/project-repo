from collections import Counter
import math
import re


def select_blocks(query, blocks, limit=12):
    def tokens(text):
        return re.findall(r"[^\W_]+", text.casefold())

    terms = set(tokens(query))
    documents = [Counter(tokens(block["text"])) for block in blocks]
    frequencies = Counter(term for doc in documents for term in terms if term in doc)
    weights = {term: math.log((len(blocks) + 1) / (count + 1)) + 1 for term, count in frequencies.items()}
    ranked = sorted(
        range(len(blocks)),
        key=lambda index: -sum(weights.get(term, 0) * math.log1p(documents[index][term]) for term in terms),
    )
    return [blocks[index] for index in sorted(ranked[:limit])]
