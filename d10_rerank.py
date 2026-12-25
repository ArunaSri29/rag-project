import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb

# --- Load ---
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_collection(name="rag_docs")

tokenized_chunks = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)


def dense_ranking(query, k=10):
    q_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    indices = [int(id.split("_")[1]) for id in results["ids"][0]]
    return list(zip(indices, results["distances"][0]))


def bm25_ranking(query, k=10):
    scores = bm25.get_scores(query.lower().split())
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(i, scores[i]) for i in top]


def rrf_merge(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (doc_index, _) in enumerate(ranking, start=1):
            scores[doc_index] = scores.get(doc_index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def rerank(query, candidate_indices, top_k=5):
    """Score (query, chunk) pairs with cross-encoder and return top_k."""
    pairs = [(query, chunks[i]) for i in candidate_indices]
    scores = rerank_model.predict(pairs)
    scores = np.asarray(scores)
    ranked = scores.argsort()[::-1][:top_k]
    return [(candidate_indices[i], float(scores[i])) for i in ranked]


def full_pipeline(query, candidates=20, top_k=5):
    """Hybrid retrieve -> RRF merge -> cross-encoder rerank."""
    dense = dense_ranking(query, k=candidates)
    sparse = bm25_ranking(query, k=candidates)
    merged = rrf_merge([dense, sparse])
    candidate_indices = [idx for idx, _ in merged[:candidates]]
    reranked = rerank(query, candidate_indices, top_k=top_k)
    return reranked


if __name__ == "__main__":
    queries = [
        "What is retrieval-augmented generation?",
        "limitations of this approach",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")

        # Hybrid only (before rerank)
        dense = dense_ranking(query, k=10)
        sparse = bm25_ranking(query, k=10)
        merged = rrf_merge([dense, sparse])[:5]

        print("\n--- Hybrid (RRF) top-5 (before rerank) ---")
        for idx, score in merged:
            print(f"  chunk_{idx}: rrf {score:.4f}")

        # After rerank
        reranked = full_pipeline(query, candidates=20, top_k=5)
        print("\n--- After cross-encoder rerank top-5 ---")
        for idx, score in reranked:
            print(f"  chunk_{idx}: rerank {score:.4f}")

    # Step 4: compare top-1 before vs after reranking
    query = "What is retrieval-augmented generation?"
    hybrid_top1 = rrf_merge([dense_ranking(query, 10), bm25_ranking(query, 10)])[0][0]
    reranked_top1 = full_pipeline(query, candidates=20, top_k=5)[0][0]

    print(f"\nHybrid top-1: chunk_{hybrid_top1}")
    print(f"Reranked top-1: chunk_{reranked_top1}")
    print(f"Top-1 changed: {hybrid_top1 != reranked_top1}")