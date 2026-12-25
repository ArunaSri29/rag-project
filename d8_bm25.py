import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb

# Load chunks from Day 3
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks")


def tokenize(text):
    """Simple whitespace + lowercase tokenizer."""
    return text.lower().split()


# Build BM25 index: tokenize every chunk
tokenized_chunks = [tokenize(c) for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)

print("BM25 index built")


def bm25_search(query, k=3):
    """Return top-k (chunk_index, score, chunk_text)."""
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(i, scores[i], chunks[i]) for i in top_indices]


# --- Dense retrieval via ChromaDB ---
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_collection(name="rag_docs")


def dense_search(query, k=3):
    """Return top-k (chunk_text, distance) from ChromaDB."""
    q_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    return results["documents"][0], results["distances"][0]


if __name__ == "__main__":
    # Test 1: BM25 only
    queries = [
        "What is retrieval-augmented generation?",
        "error code E1024",
        "limitations of this approach",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        results = bm25_search(query, k=3)
        for idx, score, text in results:
            print(f"\n  Chunk {idx} (score: {score:.4f}):")
            print(f"  {text[:180]}...")

    # Test 2: BM25 vs Dense comparison on one query
    query = "What is retrieval-augmented generation?"
    print(f"\n{'='*60}")
    print(f"COMPARISON — Query: {query}")

    print("\n--- BM25 top-3 ---")
    for idx, score, text in bm25_search(query, k=3):
        print(f"  Chunk {idx} (score: {score:.4f}): {text[:120]}...")

    print("\n--- Dense top-3 ---")
    docs, dists = dense_search(query, k=3)
    for doc, dist in zip(docs, dists):
        print(f"  distance {dist:.4f}: {doc[:120]}...")