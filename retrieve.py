"""Hybrid retrieval: dense vectors + BM25, fused with Reciprocal Rank
Fusion, then cross-encoder reranking. Store/LLM are config-swappable;
this template ships the fusion + rerank logic with clear seams."""
from dataclasses import dataclass


@dataclass
class Hit:
    text: str
    source: str
    score: float


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    fused: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            key = f"{hit.source}:{hit.text[:80]}"
            if key in fused:
                fused[key].score += 1.0 / (k + rank + 1)
            else:
                fused[key] = Hit(hit.text, hit.source, 1.0 / (k + rank + 1))
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)


def rerank(question: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
    """Plug a cross-encoder here (e.g. bge-reranker). Kept dependency-free
    in the template: returns fused order truncated to top_n."""
    return hits[:top_n]
