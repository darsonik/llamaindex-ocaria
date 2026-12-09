"""Cross-encoder reranking via Fireworks `/v1/rerank`."""

from collections.abc import Sequence

from analyst.providers.fireworks import FireworksClient
from analyst.retrieve.hybrid import RetrievedChunk


def rerank_chunks(
    query: str,
    candidates: Sequence[RetrievedChunk],
    fireworks: FireworksClient,
    *,
    top_n: int = 8,
) -> list[RetrievedChunk]:
    """Rerank candidate chunks using contextual header + content and return top-N sorted."""
    if not candidates or top_n < 1:
        return []

    passages = [chunk.rerank_text for chunk in candidates]
    rerank_hits = fireworks.rerank(
        query,
        passages,
        top_n=min(top_n, len(candidates)),
    )

    reranked: list[RetrievedChunk] = []
    for hit in rerank_hits:
        if 0 <= hit.index < len(candidates):
            reranked.append(
                candidates[hit.index].model_copy(
                    update={"rerank_score": float(hit.relevance_score)}
                )
            )

    reranked.sort(key=lambda c: float(c.rerank_score or 0.0), reverse=True)
    return reranked[:top_n]
