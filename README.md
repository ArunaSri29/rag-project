# RAG Knowledge Base Q&A System

A production-grade Retrieval-Augmented Generation (RAG) system that ingests PDF documents, performs hybrid retrieval (dense + BM25) with cross-encoder reranking, and generates grounded answers with chunk citations.

## What It Does

1. **Ingest**: Read PDF -> extract text -> split into overlapping chunks (500/50) -> embed locally -> store in ChromaDB.
2. **Retrieve**: Hybrid retrieval combining dense embeddings and BM25 keyword search via Reciprocal Rank Fusion (RRF), followed by cross-encoder reranking.
3. **Generate**: Build prompt from top chunks + question -> call LLM -> return grounded answer with `[Chunk N]` citations.
4. **Fallback**: If context lacks the answer, model responds "I cannot answer this based on the provided documents."

## Tech Stack

| Component | Choice |
|-----------|--------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| Keyword Retrieval | `rank_bm25` (BM25Okapi) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Vector DB | ChromaDB (persistent local store) |
| LLM | Groq `openai/gpt-oss-120b` (OpenAI-compatible API) |
| PDF parsing | `pypdf` |
| Env management | `python-dotenv` |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/ArunaSri29/rag-project.git
cd rag-project
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# Mac/Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install openai python-dotenv pypdf sentence-transformers chromadb rank_bm25
```

### 4. Create `.env`

```
GROQ_API_KEY=gsk_your_actual_key_here
```

### 5. Add a PDF

Place a text-based PDF named `sample.pdf` in the project root.

## Run

```bash
python rag_pipeline.py
```

Or as a module:

```python
from rag_pipeline import ingest, query
ingest("sample.pdf")
result = query("What is retrieval-augmented generation?")
print(result["answer"])
```

Reset and re-ingest:

```bash
python -c "from rag_pipeline import ingest; ingest('sample.pdf', reset=True)"
```

## Retrieval Architecture

```
User Query
   ├── Dense Retrieval (MiniLM embeddings, top-20)
   └── BM25 Keyword Retrieval (top-20)
          │
          ▼
   Reciprocal Rank Fusion (k=60) -> top-20 candidates
          │
          ▼
   Cross-Encoder Reranker (ms-marco-MiniLM-L6-v2) -> top-3
          │
          ▼
   LLM Generation (GPT-OSS-120B via Groq) + citations
```

## Quantitative Results (Week 2)

### 1. Chunk Size & Overlap Ablation (40 labeled questions, 301-chunk baseline)

| Config | Chunks | Dense@5 | Hybrid@5 | Rerank@5 |
|--------|--------|---------|----------|----------|
| 256/25 | 587 | 0.2208 | 0.2875 | 0.3167 |
| **500/50** | **301** | **0.3667** | **0.4625** | **0.5667** |
| 1024/100 | 147 | 0.3958 | 0.4958 | 0.5625 |

**Finding**: `500/50` achieves the best overall Rerank@5 (0.5667) while providing finer-grained chunks for citation than `1024/100`.

### 2. Retrieval Pipeline Lift (at 500/50)

| Configuration | Recall@5 |
|---------------|----------|
| Naive Dense | 0.3667 |
| Hybrid RRF | 0.4625 (+26.1% relative) |
| Hybrid + Cross-Encoder Rerank | **0.5667 (+54.5% relative over dense)** |

### 3. Evaluation Methodology

- **40 labeled questions** with gold chunk indices from the RAG survey PDF.
- **Recall@5** = fraction of gold chunks present in top-5 retrieved results, averaged across questions.
- **Ablation**: controlled comparison with fixed embedder, reranker, and eval set; only chunking parameters varied.

## Project Structure

```
rag-project/
├── rag_pipeline.py           # Full pipeline (ingest + hybrid+rerank query)
├── eval_set.json             # 40 labeled questions + gold chunks
├── chunks.json               # 301 chunks (500/50)
├── embeddings.npy            # 301 x 384 embeddings
├── chunk_tuning_results.json # Day 13 ablation output
├── day1_test.py ... day6_generate.py
├── d8_bm25.py
├── d9_hybrid.py
├── d10_rerank_test.py
├── d10_rerank.py
├── d11_build_eval.py
├── d11_validate.py
├── d12_check_sync.py
├── d12_recall.py
├── d13_chunk_tuning.py
├── sample.pdf                # Test document (gitignored)
├── chroma_db/                # ChromaDB store (gitignored)
├── .env                      # API key (gitignored)
└── .gitignore
```

## Week 1 & Week 2 Status

- PDF ingestion + text extraction
- Configurable chunking with overlap
- Local embedding generation
- Persistent vector store (ChromaDB)
- Top-k semantic retrieval
- Grounded generation with chunk citations
- Fallback when context doesn't contain the answer
- BM25 keyword retrieval
- Hybrid retrieval with RRF fusion
- Cross-encoder reranking
- 40-question labeled evaluation set
- Recall@5 comparison across 3 retrieval configs
- Chunk size/overlap ablation (256/25, 500/50, 1024/100)
- Hybrid + rerank integrated into production pipeline

## Next Steps (Week 3+)

- RAGAS evaluation (faithfulness, answer relevance, context precision/recall)
- Conversation memory (multi-turn)
- Citations + confidence threshold fallback
- FastAPI backend + admin dashboard
- Docker + deployment