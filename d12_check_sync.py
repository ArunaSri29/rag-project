import json
import chromadb

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="rag_docs")

print(f"chunks.json length:      {len(chunks)}")
print(f"ChromaDB collection count: {collection.count()}")

if len(chunks) != collection.count():
    print("\nMISMATCH! ChromaDB is out of sync with chunks.json.")
    print("You must rebuild ChromaDB with the 301 chunks before running eval.")
else:
    print("\nIn sync. Safe to proceed.")