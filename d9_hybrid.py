import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb

# --- Load everything ---
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_collection(name="rag_docs")

# Build BM25 index
tokenized_chunks = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)


def dense_ranking(query, k=10):
    """Return list of (chunk_index, score) sorted by dense similarity."""
    q_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    # Chroma returns ids like "chunk_42" -> extract index
    indices = [int(id.split("_")[1]) for id in results["ids"][0]]
    distances = results["distances"][0]
    return list(zip(indices, distances))


def bm25_ranking(query, k=10):
    """Return list of (chunk_index, score) sorted by BM25 score."""
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(i, scores[i]) for i in top]


def rrf_merge(rankings, k=60):
    """
    rankings: list of lists, each list is [(doc_index, score), ...] sorted best-first.
    Returns: list of (doc_index, rrf_score) sorted descending.
    """
    scores = {}
    for ranking in rankings:
        for rank, (doc_index, _) in enumerate(ranking, start=1):
            scores[doc_index] = scores.get(doc_index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(query, k=5, candidates=10):
    """Get top candidates from both retrievers, merge with RRF, return top k."""
    dense = dense_ranking(query, k=candidates)
    sparse = bm25_ranking(query, k=candidates)
    merged = rrf_merge([dense, sparse])
    return merged[:k]


if __name__ == "__main__":
    queries = [
        "What is retrieval-augmented generation?",
        "limitations of this approach",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")

        print("\n--- Dense top-5 ---")
        for idx, dist in dense_ranking(query, k=5):
            print(f"  chunk_{idx}: distance {dist:.4f}")

        print("\n--- BM25 top-5 ---")
        for idx, score in bm25_ranking(query, k=5):
            print(f"  chunk_{idx}: score {score:.4f}")

        print("\n--- Hybrid (RRF) top-5 ---")
        for idx, rrf_score in hybrid_search(query, k=5):
            print(f"  chunk_{idx}: rrf {rrf_score:.4f}")

    # Step 3: RRF sanity check
    merged = hybrid_search("What is retrieval-augmented generation?", k=5)
    assert all(
        merged[i][1] >= merged[i + 1][1] for i in range(len(merged) - 1)
    ), "RRF not sorted"
    print("\nRRF sanity check passed")