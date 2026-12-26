import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

# Load the base extracted text (from Day 2)
with open("extracted.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

# Load existing eval set (gold chunks are indices into 500/50 chunks)
with open("eval_set.json", "r", encoding="utf-8") as f:
    eval_set = json.load(f)

# Load existing 500/50 chunks to get the text of each gold chunk
with open("chunks.json", "r", encoding="utf-8") as f:
    old_chunks = json.load(f)

# Get the text of each gold chunk for each question
for item in eval_set:
    item["gold_texts"] = [old_chunks[i] for i in item["gold_chunks"]]

print(f"Loaded {len(eval_set)} questions, {len(full_text)} chars, {len(old_chunks)} old chunks")


def chunk_text(text, chunk_size, chunk_overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


def map_gold_to_new(gold_texts, new_chunks):
    """
    Map each gold chunk text to the new chunk indices that contain it.
    Matches the first 80 chars (fallback 40 chars) of each old gold chunk
    inside the newly built chunks.
    """
    mapped = []
    for gt in gold_texts:
        probe = gt[:80]
        found = False
        for i, c in enumerate(new_chunks):
            if probe in c:
                mapped.append(i)
                found = True
                break
        if not found:
            probe = gt[:40]
            for i, c in enumerate(new_chunks):
                if probe in c:
                    mapped.append(i)
                    break
    return sorted(set(mapped))


def evaluate_config(chunk_size, chunk_overlap, embed_model, rerank_model):
    new_chunks = chunk_text(full_text, chunk_size, chunk_overlap)
    print(f"\n=== chunk_size={chunk_size}, overlap={chunk_overlap} -> {len(new_chunks)} chunks ===")

    # Build BM25
    tokenized = [c.lower().split() for c in new_chunks]
    bm25 = BM25Okapi(tokenized)

    # Build dense embeddings (in-memory, no ChromaDB needed)
    embeddings = embed_model.encode(new_chunks, show_progress_bar=False)

    def dense_search(q, k=10):
        q_vec = embed_model.encode(q)
        sims = embeddings @ q_vec / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_vec) + 1e-8
        )
        top = np.argsort(sims)[::-1][:k]
        return list(top)

    def bm25_search(q, k=20):
        scores = bm25.get_scores(q.lower().split())
        return list(np.argsort(scores)[::-1][:k])

    def hybrid_search(q, k=10, candidates=20, use_rerank=False):
        dense_top = dense_search(q, k=candidates)
        bm25_top = bm25_search(q, k=candidates)
        rrf = {}
        for rank, idx in enumerate(dense_top, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(bm25_top, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        merged = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)][:candidates]

        if not use_rerank:
            return merged[:k]

        pairs = [(q, new_chunks[i]) for i in merged]
        ce_scores = np.asarray(rerank_model.predict(pairs))
        order = ce_scores.argsort()[::-1]
        return [merged[i] for i in order[:k]]

    r5_dense, r5_hybrid, r5_rerank = [], [], []
    r10_dense, r10_hybrid, r10_rerank = [], [], []

    for item in eval_set:
        q = item["question"]
        gold_new = map_gold_to_new(item["gold_texts"], new_chunks)
        if not gold_new:
            continue
        gold_set = set(gold_new)

        d = dense_search(q, k=10)
        h = hybrid_search(q, k=10, use_rerank=False)
        r = hybrid_search(q, k=10, use_rerank=True)

        r5_dense.append(len(set(d[:5]) & gold_set) / len(gold_set))
        r10_dense.append(len(set(d[:10]) & gold_set) / len(gold_set))
        r5_hybrid.append(len(set(h[:5]) & gold_set) / len(gold_set))
        r10_hybrid.append(len(set(h[:10]) & gold_set) / len(gold_set))
        r5_rerank.append(len(set(r[:5]) & gold_set) / len(gold_set))
        r10_rerank.append(len(set(r[:10]) & gold_set) / len(gold_set))

    print(f"  Naive Dense    Recall@5={np.mean(r5_dense):.4f}  Recall@10={np.mean(r10_dense):.4f}")
    print(f"  Hybrid RRF     Recall@5={np.mean(r5_hybrid):.4f}  Recall@10={np.mean(r10_hybrid):.4f}")
    print(f"  Hybrid+Rerank  Recall@5={np.mean(r5_rerank):.4f}  Recall@10={np.mean(r10_rerank):.4f}")

    return {
        "chunk_size": chunk_size,
        "overlap": chunk_overlap,
        "n_chunks": len(new_chunks),
        "dense_r5": float(np.mean(r5_dense)),
        "dense_r10": float(np.mean(r10_dense)),
        "hybrid_r5": float(np.mean(r5_hybrid)),
        "hybrid_r10": float(np.mean(r10_hybrid)),
        "rerank_r5": float(np.mean(r5_rerank)),
        "rerank_r10": float(np.mean(r10_rerank)),
    }


if __name__ == "__main__":
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    results = []
    for size, overlap in [(256, 25), (500, 50), (1024, 100)]:
        results.append(evaluate_config(size, overlap, embed_model, rerank_model))

    with open("chunk_tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"{'Config':<18} {'Chunks':>7} {'Dense@5':>9} {'Hybrid@5':>9} {'Rerank@5':>9}")
    print("-" * 70)
    for r in results:
        label = f"{r['chunk_size']}/{r['overlap']}"
        print(f"{label:<18} {r['n_chunks']:>7} {r['dense_r5']:>9.4f} {r['hybrid_r5']:>9.4f} {r['rerank_r5']:>9.4f}")
    print("=" * 70)