from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

query = "What is retrieval-augmented generation?"
passages = [
    "RAG combines retrieval with generation to ground answers in documents.",
    "The weather today is sunny with a high of 25 degrees.",
    "Retrieval-augmented generation uses a retriever and a generator.",
]

pairs = [(query, p) for p in passages]
scores = model.predict(pairs)

for passage, score in zip(passages, scores):
    print(f"{score:8.4f} | {passage[:80]}")