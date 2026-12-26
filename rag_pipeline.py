"""
RAG Pipeline (Week 2): PDF -> chunks -> embeddings -> ChromaDB -> Hybrid Retrieval -> Rerank -> grounded answer.
"""
import os
import json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

load_dotenv()

# --- Constants ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
COLLECTION_NAME = "rag_docs"
CHROMA_PATH = "chroma_db"
RRF_K = 60


def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


def ingest(pdf_path, reset=False):
    """Extract -> chunk -> embed -> store in ChromaDB. Also writes chunks.json."""
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Deleted existing collection.")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() > 0:
        print(f"Collection already has {collection.count()} items; skipping ingest.")
        return collection

    text = extract_pdf_text(pdf_path)
    chunks = chunk_text(text)
    print(f"Extracted {len(text)} chars, {len(chunks)} chunks.")

    embeddings = model.encode(chunks, show_progress_bar=True)
    np.save("embeddings.npy", embeddings)
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings.tolist(),
        documents=chunks,
        metadatas=[{"source": pdf_path, "chunk_index": i} for i in range(len(chunks))],
    )
    print(f"Ingested {collection.count()} chunks into ChromaDB.")
    return collection


def _load_resources():
    embed_model = SentenceTransformer(EMBED_MODEL)
    rerank_model = CrossEncoder(RERANK_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    with open("chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    tokenized_chunks = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return embed_model, rerank_model, collection, chunks, bm25


def _dense_candidates(query, embed_model, collection, k=20):
    q_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    return [int(id.split("_")[1]) for id in results["ids"][0]]


def _bm25_candidates(query, bm25, k=20):
    scores = bm25.get_scores(query.lower().split())
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]


def _rrf_merge(dense_ids, bm25_ids, k_rrf=RRF_K):
    scores = {}
    for rank, idx in enumerate(dense_ids, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    for rank, idx in enumerate(bm25_ids, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def query(question, k=3, mode="hybrid_rerank", candidates=20):
    """
    Retrieve chunks and generate grounded answer.
    mode: 'dense' | 'hybrid' | 'hybrid_rerank'
    """
    embed_model, rerank_model, collection, chunks, bm25 = _load_resources()

    dense_ids = _dense_candidates(question, embed_model, collection, k=candidates)
    bm25_ids = _bm25_candidates(question, bm25, k=candidates)
    merged = _rrf_merge(dense_ids, bm25_ids)

    if mode == "dense":
        final_ids = dense_ids[:k]
    elif mode == "hybrid":
        final_ids = [idx for idx, _ in merged[:k]]
    else:  # hybrid_rerank
        candidate_ids = [idx for idx, _ in merged[:candidates]]
        pairs = [(question, chunks[i]) for i in candidate_ids]
        ce_scores = np.asarray(rerank_model.predict(pairs))
        order = ce_scores.argsort()[::-1]
        final_ids = [candidate_ids[i] for i in order[:k]]

    final_chunks = [chunks[i] for i in final_ids]
    context = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(final_chunks))

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the context does not contain the answer, "
        "say 'I cannot answer this based on the provided documents.' "
        "Cite chunk numbers like [Chunk N]."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    llm = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "chunks": final_chunks,
        "chunk_indices": final_ids,
        "usage": {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    }


if __name__ == "__main__":
    ingest("sample.pdf")
    result = query("What are the limitations of this approach?")
    print(f"\n{'='*60}\nANSWER:\n{result['answer']}\n{'='*60}")
    print(f"Chunks used: {result['chunk_indices']}")
    print(f"Tokens: in={result['usage']['input']}, out={result['usage']['output']}")

    
# """
# RAG Pipeline: PDF -> chunks -> embeddings -> ChromaDB -> grounded answer.
# """
# import os
# import json
# from dotenv import load_dotenv
# from openai import OpenAI
# from sentence_transformers import SentenceTransformer
# import chromadb
# from pypdf import PdfReader

# load_dotenv()

# # --- Constants ---
# CHUNK_SIZE = 500
# CHUNK_OVERLAP = 50
# EMBED_MODEL = "all-MiniLM-L6-v2"
# LLM_MODEL = "openai/gpt-oss-120b"
# COLLECTION_NAME = "rag_docs"
# CHROMA_PATH = "chroma_db"


# def extract_pdf_text(pdf_path):
#     """Read a PDF and return its full text."""
#     reader = PdfReader(pdf_path)
#     pages = [page.extract_text() or "" for page in reader.pages]
#     return "\n".join(pages)


# def chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
#     """Split text into overlapping chunks."""
#     if chunk_overlap >= chunk_size:
#         raise ValueError("chunk_overlap must be < chunk_size")
#     chunks = []
#     start = 0
#     while start < len(text):
#         end = start + chunk_size
#         chunks.append(text[start:end])
#         start = end - chunk_overlap
#     return chunks


# def ingest(pdf_path, reset=False):
#     """
#     Ingest a PDF: extract -> chunk -> embed -> store in ChromaDB.
#     If reset=True, drop the collection first.
#     """
#     model = SentenceTransformer(EMBED_MODEL)
#     client = chromadb.PersistentClient(path=CHROMA_PATH)

#     if reset:
#         try:
#             client.delete_collection(COLLECTION_NAME)
#             print("Deleted existing collection.")
#         except Exception:
#             pass

#     collection = client.get_or_create_collection(name=COLLECTION_NAME)

#     if collection.count() > 0:
#         print(f"Collection already has {collection.count()} items; skipping ingest.")
#         return collection

#     text = extract_pdf_text(pdf_path)
#     chunks = chunk_text(text)
#     print(f"Extracted {len(text)} chars, {len(chunks)} chunks.")

#     embeddings = model.encode(chunks, show_progress_bar=True)

#     collection.add(
#         ids=[f"chunk_{i}" for i in range(len(chunks))],
#         embeddings=embeddings.tolist(),
#         documents=chunks,
#         metadatas=[{"source": pdf_path, "chunk_index": i} for i in range(len(chunks))],
#     )
#     print(f"Ingested {collection.count()} chunks into ChromaDB.")
#     return collection


# def query(question, k=3):
#     """Retrieve top-k chunks and generate a grounded answer."""
#     embed_model = SentenceTransformer(EMBED_MODEL)
#     client = chromadb.PersistentClient(path=CHROMA_PATH)
#     collection = client.get_collection(name=COLLECTION_NAME)

#     q_vec = embed_model.encode(question).tolist()
#     results = collection.query(query_embeddings=[q_vec], n_results=k)
#     chunks = results["documents"][0]
#     distances = results["distances"][0]

#     context = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(chunks))
#     system_prompt = (
#         "You are a helpful assistant. Answer the user's question using ONLY "
#         "the provided context. If the context does not contain the answer, "
#         "say 'I cannot answer this based on the provided documents.' "
#         "Cite chunk numbers like [Chunk N]."
#     )
#     user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

#     llm = OpenAI(
#         api_key=os.getenv("GROQ_API_KEY"),
#         base_url="https://api.groq.com/openai/v1",
#     )
#     response = llm.chat.completions.create(
#         model=LLM_MODEL,
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt},
#         ],
#     )

#     return {
#         "answer": response.choices[0].message.content,
#         "chunks": chunks,
#         "distances": distances,
#         "usage": {
#             "input": response.usage.prompt_tokens,
#             "output": response.usage.completion_tokens,
#         },
#     }


# if __name__ == "__main__":
#     # Ingest sample.pdf if not already done
#     ingest("sample.pdf")

#     # Ask a question
#     result = query("What is retrieval-augmented generation?")
#     print(f"\n{'='*60}\nANSWER:\n{result['answer']}\n{'='*60}")
#     print(f"Tokens: in={result['usage']['input']}, out={result['usage']['output']}")