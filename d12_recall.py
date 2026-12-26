import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb

# --- Load data ---
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open("eval_set.json", "r", encoding="utf-8") as f:
    eval_set = json.load(f)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="rag_docs")

tokenized_chunks = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)


# --- Retriever 1: Naive Dense ---
def retrieve_dense(query, k=10):
    q_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    return [int(id.split("_")[1]) for id in results["ids"][0]]


# --- Retriever 2: Hybrid RRF ---
def retrieve_hybrid(query, k=10, candidates=20):
    # dense candidates
    q_vec = embed_model.encode(query).tolist()
    dense_res = collection.query(query_embeddings=[q_vec], n_results=candidates)
    dense_ids = [int(id.split("_")[1]) for id in dense_res["ids"][0]]
    dense_ranked = [(idx, rank) for rank, idx in enumerate(dense_ids, start=1)]

    # bm25 candidates
    scores = bm25.get_scores(query.lower().split())
    top_bm25 = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidates]
    bm25_ranked = [(idx, rank) for rank, idx in enumerate(top_bm25, start=1)]

    # RRF merge
    rrf_scores = {}
    for idx, rank in dense_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
    for idx, rank in bm25_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in merged[:k]]


# --- Retriever 3: Hybrid + Cross-Encoder Rerank ---
def retrieve_hybrid_rerank(query, k=10, candidates=20):
    # get hybrid candidates (no need to limit to k yet)
    dense_candidates = retrieve_dense(query, k=candidates)
    scores_bm25 = bm25.get_scores(query.lower().split())
    bm25_candidates = sorted(range(len(scores_bm25)), key=lambda i: scores_bm25[i], reverse=True)[:candidates]

    dense_ranked = [(idx, rank) for rank, idx in enumerate(dense_candidates, start=1)]
    bm25_ranked = [(idx, rank) for rank, idx in enumerate(bm25_candidates, start=1)]

    rrf_scores = {}
    for idx, rank in dense_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
    for idx, rank in bm25_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

    merged_candidates = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:candidates]]

    # rerank with cross-encoder
    pairs = [(query, chunks[i]) for i in merged_candidates]
    ce_scores = np.asarray(rerank_model.predict(pairs))
    reranked_order = ce_scores.argsort()[::-1]
    return [merged_candidates[i] for i in reranked_order[:k]]


# --- Recall calculation ---
def recall_at_k(retrieved_indices, gold_indices, k):
    retrieved_topk = set(retrieved_indices[:k])
    gold_set = set(gold_indices)
    if not gold_set:
        return 0.0
    return len(retrieved_topk & gold_set) / len(gold_set)


def evaluate(retriever_fn, name):
    r5_list, r10_list = [], []
    for item in eval_set:
        q = item["question"]
        gold = item["gold_chunks"]
        retrieved = retriever_fn(q, k=10)
        r5_list.append(recall_at_k(retrieved, gold, 5))
        r10_list.append(recall_at_k(retrieved, gold, 10))
    avg_r5 = sum(r5_list) / len(r5_list)
    avg_r10 = sum(r10_list) / len(r10_list)
    print(f"\n=== {name} ===")
    print(f"  Recall@5:  {avg_r5:.4f}")
    print(f"  Recall@10: {avg_r10:.4f}")
    return avg_r5, avg_r10


if __name__ == "__main__":
    print(f"Evaluating {len(eval_set)} questions across 3 retrieval configurations...\n")
    r5_dense, r10_dense = evaluate(retrieve_dense, "Naive Dense")
    r5_hybrid, r10_hybrid = evaluate(retrieve_hybrid, "Hybrid RRF")
    r5_rerank, r10_rerank = evaluate(retrieve_hybrid_rerank, "Hybrid + Cross-Encoder Rerank")

    print("\n" + "=" * 60)
    print(f"{'Configuration':<32} {'Recall@5':>10} {'Recall@10':>10}")
    print("-" * 60)
    print(f"{'Naive Dense':<32} {r5_dense:>10.4f} {r10_dense:>10.4f}")
    print(f"{'Hybrid RRF':<32} {r5_hybrid:>10.4f} {r10_hybrid:>10.4f}")
    print(f"{'Hybrid + Rerank':<32} {r5_rerank:>10.4f} {r10_rerank:>10.4f}")
    print("=" * 60)