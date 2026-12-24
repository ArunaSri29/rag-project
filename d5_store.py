import json
import numpy as np
import chromadb

# Load chunks and embeddings from Day 3 and Day 4
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embeddings = np.load("embeddings.npy")
print(f"Loaded {len(chunks)} chunks, embeddings shape {embeddings.shape}")

# Create a persistent ChromaDB client (saves to ./chroma_db folder)
client = chromadb.PersistentClient(path="chroma_db")

# Create (or get) a collection
collection = client.get_or_create_collection(name="rag_docs")

# Add chunks + embeddings + ids
ids = [f"chunk_{i}" for i in range(len(chunks))]

collection.add(
    ids=ids,
    embeddings=embeddings.tolist(),   # ChromaDB wants plain lists
    documents=chunks,
    metadatas=[{"source": "sample.pdf", "chunk_index": i} for i in range(len(chunks))],
)

print(f"Collection now has {collection.count()} items")