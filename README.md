# RAG Knowledge Base Q&A System

A Retrieval-Augmented Generation (RAG) system that ingests PDF documents, retrieves relevant chunks, and generates grounded answers with chunk citations.

## What It Does

1. **Ingest**: Read a PDF, extract text, split into overlapping chunks, embed each chunk locally, store vectors in ChromaDB.
2. **Retrieve**: Embed a question, find the top-k most similar chunks from the vector store.
3. **Generate**: Build a prompt from the retrieved chunks + question, call an LLM, return an answer with chunk citations.

## Tech Stack

| Component | Choice |
|-----------|--------|
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (local, free) |
| Vector DB | ChromaDB (persistent local store) |
| LLM | Groq openai/gpt-oss-120b (OpenAI-compatible API) |
| PDF parsing | pypdf |
| Env management | python-dotenv |

## Prerequisites

- Python 3.11 or 3.12 installed and on PATH
- A Groq API key (free, no credit card): https://console.groq.com
- A text-based PDF file (not a scanned image)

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

You should see `(.venv)` at the start of your terminal prompt.

### 3. Install dependencies

```bash
pip install openai python-dotenv pypdf sentence-transformers chromadb
```

### 4. Create the .env file

Create a file named `.env` in the project root with:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

Replace `gsk_your_actual_key_here` with your Groq API key.

### 5. Add a PDF

Place a text-based PDF named `sample.pdf` in the project root.

## Run

### Option A: Run the full pipeline

```bash
python rag_pipeline.py
```

This will:
- Ingest `sample.pdf` if the vector store is empty (extract, chunk, embed, store)
- Ask a test question and print the grounded answer with citations
- Print token usage

### Option B: Use the pipeline as a module

```python
from rag_pipeline import ingest, query

# Ingest (skips if collection already has data)
ingest("sample.pdf")

# Ask a question
result = query("What is retrieval-augmented generation?")
print(result["answer"])
print(result["usage"])
```

### Option C: Reset and re-ingest

If you change `sample.pdf` or want to rebuild the vector store:

```bash
python -c "from rag_pipeline import ingest; ingest('sample.pdf', reset=True)"
```

## How It Works

- **Chunking**: 500 characters per chunk, 50 character overlap. Overlap prevents splitting a sentence across chunk boundaries.
- **Retrieval**: cosine similarity between the query embedding and stored chunk embeddings; top-3 chunks are retrieved.
- **Generation**: retrieved chunks are labeled [Chunk 1], [Chunk 2], ... and injected into the prompt. The system prompt instructs the model to answer only from context and cite chunk numbers.
- **Fallback**: if the context doesn't contain the answer, the model responds "I cannot answer this based on the provided documents."

## Project Structure

```
rag-project/
├── rag_pipeline.py      # Full pipeline (ingest + query)
├── day1_test.py         # Day 1: first LLM call
├── day2_pdf.py          # Day 2: PDF extraction
├── day3_chunk.py        # Day 3: chunking
├── day4_embed.py        # Day 4: embeddings
├── day5_store.py        # Day 5: ChromaDB store
├── day5_query.py        # Day 5: ChromaDB query
├── day6_generate.py     # Day 6: grounded generation
├── sample.pdf           # Test document (gitignored)
├── chunks.json          # Extracted chunks (Day 3 output)
├── embeddings.npy       # Embeddings (Day 4 output)
├── chroma_db/           # ChromaDB store (gitignored)
├── .env                 # API key (gitignored)
└── .gitignore
```

## Week 1 Status

- ✅ PDF ingestion + text extraction
- ✅ Configurable chunking with overlap
- ✅ Local embedding generation
- ✅ Persistent vector store (ChromaDB)
- ✅ Top-k semantic retrieval
- ✅ Grounded generation with chunk citations
- ✅ Fallback when context doesn't contain the answer

## Next Steps (Week 2+)

- Hybrid retrieval (dense + BM25 keyword search)
- Cross-encoder reranking
- RAGAS evaluation with faithfulness / precision / recall metrics
- Conversation memory
- FastAPI backend + admin dashboard
- Docker deployment