from sentence_transformers import SentenceTransformer
from numpy.linalg import norm

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sat on the mat.",
    "A dog slept on the rug.",
    "Stock markets fell sharply today.",
]

embeddings = model.encode(sentences)

print(f"Embedding shape: {embeddings.shape}")
print(f"Each sentence is now a vector of {embeddings.shape[1]} numbers")

def cosine(a, b):
    return float(a @ b / (norm(a) * norm(b)))

print(f"\ncat vs dog:   {cosine(embeddings[0], embeddings[1]):.4f}")
print(f"cat vs stock: {cosine(embeddings[0], embeddings[2]):.4f}")
print(f"dog vs stock: {cosine(embeddings[1], embeddings[2]):.4f}")