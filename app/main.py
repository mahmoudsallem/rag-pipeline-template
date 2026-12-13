"""FastAPI /ask endpoint: retrieve → rerank → grounded answer with citations.

The LLM call is behind a small seam (generate_answer) so any provider —
hosted API or a local vLLM server — can be plugged in via config.
If retrieval confidence is low, the endpoint refuses instead of guessing.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .retrieve import Hit, reciprocal_rank_fusion, rerank

app = FastAPI(title="RAG Pipeline", version="0.1.0")

MIN_SCORE = 0.01  # fused-score floor below which we refuse to answer


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]


def dense_search(question: str, k: int = 50) -> list[Hit]:
    """Seam: embed the question and query your vector store (pgvector/Qdrant)."""
    raise NotImplementedError("wire your embedding model + vector store here")


def bm25_search(question: str, k: int = 50) -> list[Hit]:
    """Seam: keyword search over the same chunks (e.g. Postgres tsvector)."""
    raise NotImplementedError("wire your BM25 index here")


def generate_answer(question: str, hits: list[Hit]) -> str:
    """Seam: call your LLM with the retrieved context and a grounding prompt:
    answer only from the context, cite sources, say 'I don't know' otherwise."""
    raise NotImplementedError("wire your LLM provider here")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    fused = reciprocal_rank_fusion(
        [dense_search(req.question), bm25_search(req.question)]
    )
    top = rerank(req.question, fused, top_n=5)
    if not top or top[0].score < MIN_SCORE:
        return AskResponse(
            answer="I don't have enough information in the indexed documents to answer that.",
            citations=[],
        )
    return AskResponse(
        answer=generate_answer(req.question, top),
        citations=sorted({h.source for h in top}),
    )
