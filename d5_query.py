from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model (same one used for indexing)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to the existing collection
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="rag_docs")

queries = [
    "What is retrieval-augmented generation?",
    "What evaluation metrics are used?",
    "What are the limitations of this approach?",
]

for query in queries:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    query_vec = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=3)
    for i, (doc, dist) in enumerate(zip(results["documents"][0], results["distances"][0])):
        print(f"\n  Result {i+1} (distance: {dist:.4f}):")
        print(f"  {doc[:180]}...")