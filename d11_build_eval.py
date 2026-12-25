import json

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks")

# Define questions and keyword patterns to locate their gold chunks
question_specs = [
    ("What is retrieval-augmented generation?", ["Retrieval-Augmented Generation (RAG) has emerged", "conditioning generation on external evidence"]),
    ("What are the three modules of a RAG system?", ["three modules", "Query Encoder"]),
    ("What is the mathematical formulation of RAG?", ["P (y | x)", "P(y | x)", "top-𝑘 documents"]),
    ("What are the four categories in the RAG taxonomy?", ["retriever-centric, generator-centric", "hybrid, and robustness-oriented"]),
    ("What is query-driven retrieval?", ["Query-Driven Retrieval", "RQ-RAG"]),
    ("What is retriever-centric adaptation?", ["Retriever-Centric Adaptation", "Re2G"]),
    ("What is granularity-aware retrieval?", ["Granularity-Aware Retrieval", "LongRAG"]),
    ("What is faithfulness-aware decoding?", ["Faithfulness-Aware Decoding", "SELF-RAG"]),
    ("What is context compression and utility filtering?", ["Context Compression and Utility Filtering", "FiD-Light"]),
    ("What is retrieval-guided generation?", ["Retrieval-Guided Generation", "AU-RAG"]),
    ("What is iterative or multi-round retrieval?", ["Iterative or Multi-Round Retrieval", "IM-RAG"]),
    ("What is utility-driven joint optimization?", ["Utility-Driven Joint Optimization", "Stochastic RAG"]),
    ("What is dynamic retrieval triggering?", ["Dynamic Retrieval Triggering", "DRAGIN"]),
    ("What is noise-adaptive training?", ["Noise-Adaptive Training Objectives", "RAAT"]),
    ("What is hallucination-aware decoding?", ["Hallucination-Aware Decoding Constraints", "RAGTruth"]),
    ("What is adversarial robustness in RAG?", ["Adversarial Robustness and Security", "BadRAG"]),
    ("What are the five core areas of RAG enhancement?", ["five core areas of optimization", "retrieval, filtering, efficiency, robustness, and reranking"]),
    ("What is adaptive retrieval?", ["Adaptive retrieval dynamically adjusts", "TA-ARE"]),
    ("What is multi-source retrieval?", ["Multi-source retrieval targets", "AU-RAG"]),
    ("What is query refinement?", ["Query refinement techniques", "RQ-RAG"]),
    ("What is hybrid and structured retrieval?", ["Hybrid and structured retrieval", "M-RAG"]),
    ("What are lexical filters in RAG?", ["Lexical filters such as FILCO", "STRINC"]),
    ("What is information-theoretic filtering?", ["Information-theoretic methods like IB Filtering"]),
    ("What are self-supervised filtering methods?", ["Self-supervised methods like SEER", "RAG-Ex"]),
    ("What are efficiency enhancements in RAG?", ["Efficiency Enhancements", "Sparse context selection"]),
    ("What is sparse context selection?", ["Sparse context selection", "Sparse RAG"]),
    ("What is inference acceleration?", ["Inference acceleration strategies", "FiD-Light"]),
    ("What is caching and redundancy reduction?", ["Caching and redundancy reduction", "RAGCache"]),
    ("What is retrieval faithfulness?", ["Retrieval faithfulness and answer relevance", "Rich Answer Encoding"]),
    ("What are the three areas of robustness enhancement?", ["Noise mitigation", "Hallucination reduction", "Security defenses"]),
    ("What is noise mitigation?", ["Noise mitigation strategies", "RAAT"]),
    ("What is hallucination reduction?", ["Hallucination reduction techniques", "Structured RAG"]),
    ("What are security defenses in RAG?", ["Security defenses focus on adversarial", "BadRAG"]),
    ("What are the three key areas of reranking enhancement?", ["Reranking plays a vital role", "adaptive reranking, unified pipelines"]),
    ("What is adaptive reranking?", ["Adaptive reranking methods", "RLT"]),
    ("What are unified reranking pipelines?", ["Unified reranking pipelines", "RankRAG"]),
    ("What is fusion-based reranking?", ["Fusion-based reranking strategies", "RAG-Fusion"]),
    ("What is the RAG workflow shown in Figure 1?", ["Fig. 1. Retrieval-Augmented Generation (RAG) workflow", "User query is processed by the retriever"]),
    ("What is the taxonomy of RAG architectures?", ["Taxonomy of RAG Architectures", "Retriever-Based RAG Systems"]),
    ("What are the evaluation dimensions for RAG systems?", ["Evaluation Dimensions", "Context Relevance"]),
]

eval_set = []

for question, patterns in question_specs:
    hits = []
    for pat in patterns:
        for i, c in enumerate(chunks):
            if pat.lower() in c.lower():
                if i not in hits:
                    hits.append(i)
    hits = sorted(hits)[:3]  # keep up to 3 closest chunks
    eval_set.append({
        "question": question,
        "gold_chunks": hits
    })
    print(f"Q: {question[:50]:50s} -> {hits}")

with open("eval_set.json", "w", encoding="utf-8") as f:
    json.dump(eval_set, f, indent=2, ensure_ascii=False)

print(f"\nSaved {len(eval_set)} questions to eval_set.json")