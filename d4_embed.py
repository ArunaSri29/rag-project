import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Load chunks from Day 3
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks")

# Load embedding model (downloads on first run, ~80MB)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Encode all chunks
embeddings = model.encode(chunks, show_progress_bar=True)

print(f"Embeddings shape: {embeddings.shape}")
print(f"Embedding dimension: {embeddings.shape[1]}")

# Save to disk for Day 5
np.save("embeddings.npy", embeddings)

print("Saved embeddings.npy")


# Sanity check: ask a question and find the closest chunks
def cosine_similarity(query_vec, matrix):
    """Compute cosine similarity between a query vector and all rows of matrix."""
    norms = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query_vec)
    return (matrix @ query_vec) / (norms * query_norm)


query = "What is retrieval-augmented generation?"
query_vec = model.encode(query)
scores = cosine_similarity(query_vec, embeddings)

# Top 3 chunks
top_indices = np.argsort(scores)[::-1][:3]

print(f"\nQuery: {query}")
for i in top_indices:
    print(f"\n--- Chunk {i} (score: {scores[i]:.4f}) ---")
    print(chunks[i][:200])