# RAG Pipeline Template

A production-shaped reference architecture for Retrieval-Augmented Generation:
ingestion → chunking → embedding → vector store → hybrid retrieval →
reranking → grounded generation, with an evaluation harness.

> Generic template with sample data only — no proprietary code or documents.
> Swap the embedding model, vector store, and LLM via config.

## Architecture

```
documents ─► loader ─► chunker ─► embedder ─► vector store (pgvector/Qdrant)
                                                    │
question ─► hybrid retriever (dense + BM25) ─► reranker ─► LLM (grounded,
             with citations + "I don't know" fallback)
                                                    │
                              eval harness: recall@k, faithfulness, latency
```

## Design choices worth stealing

- **Hybrid retrieval** (dense vectors + BM25): dense alone misses exact
  terms (error codes, product names); BM25 alone misses paraphrase.
- **Reranking** the top-50 down to top-5 with a cross-encoder is the single
  biggest quality lever after chunking.
- **Chunking by structure**, not fixed windows: respect headings/paragraphs,
  keep ~10–15% overlap, store source + page metadata for citations.
- **Grounded answers with citations** and an explicit refusal path when
  retrieval confidence is low — hallucination control is a product feature.
- **Eval before tuning**: a small golden set (50–200 Q/A pairs) measuring
  recall@k and answer faithfulness beats eyeballing demos.

## Status: reference skeleton with explicit seams

Implemented and tested: structure-aware chunking, Reciprocal Rank Fusion,
the /ask endpoint shape with citations and a low-confidence refusal path,
ingestion loading/chunking, pgvector Compose service.
Seams you wire yourself (marked `NotImplementedError` with guidance):
embedding + vector-store upsert, dense/BM25 search, cross-encoder rerank
(the shipped `rerank()` keeps fused order), and the LLM call. The quick
start below runs once those seams are wired to your providers.

## Quick start

```bash
cp .env.example .env
docker compose up -d          # pgvector
python -m app.ingest data/sample/
uvicorn app.main:app --port 8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"What does the sample doc say about refunds?"}'
```

## Layout

```
app/
  config.py     env-based settings
  chunking.py   structure-aware chunker
  ingest.py     load → chunk → embed → store
  retrieve.py   hybrid search + rerank
  main.py       FastAPI /ask endpoint with citations
tests/          chunker + retrieval unit tests
```

## License

MIT
