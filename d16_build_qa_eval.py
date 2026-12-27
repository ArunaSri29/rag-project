import json

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks")

# 30 core questions based on the RAG survey PDF
# Each entry: question, probe (to verify gold chunk), ground_truth (from PDF)
qa_specs = [
    {
        "question": "What is retrieval-augmented generation?",
        "probe": "Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm",
        "ground_truth": "Retrieval-Augmented Generation (RAG) is a powerful paradigm that enhances large language models by conditioning generation on external evidence retrieved at inference time."
    },
    {
        "question": "What limitations of parametric knowledge does RAG address?",
        "probe": "factual inconsistency and domain inflexibility",
        "ground_truth": "RAG addresses critical limitations of parametric knowledge storage, such as factual inconsistency and domain inflexibility."
    },
    {
        "question": "What new challenges does RAG introduce?",
        "probe": "retrieval quality, grounding fidelity",
        "ground_truth": "RAG introduces new challenges in retrieval quality, grounding fidelity, pipeline efficiency, and robustness against noisy or adversarial inputs."
    },
    {
        "question": "What are the four architectural categories in the RAG taxonomy?",
        "probe": "retriever-centric, generator-centric, hybrid, and robustness-oriented",
        "ground_truth": "The taxonomy categorizes RAG architectures into retriever-centric, generator-centric, hybrid, and robustness-oriented designs."
    },
    {
        "question": "What are the three modules of a RAG system?",
        "probe": "At a high level, a RAG system consists of three modules",
        "ground_truth": "A RAG system consists of three modules: a Query Encoder, a Retriever, and a Generator."
    },
    {
        "question": "What does the Query Encoder do in a RAG system?",
        "probe": "Query Encoder: Encodes the input",
        "ground_truth": "The Query Encoder encodes the input into a query representation q, which is used to retrieve relevant documents, either via a neural encoder or a rule-based template."
    },
    {
        "question": "What does the Retriever do in a RAG system?",
        "probe": "Retriever: Given the query",
        "ground_truth": "Given the query q, the Retriever fetches a ranked list of documents d1, d2, ..., dk from a corpus C using sparse (e.g., BM25), dense (e.g., DPR), hybrid, or generative retrievers."
    },
    {
        "question": "What does the Generator do in a RAG system?",
        "probe": "Generator: The generator conditions on the input",
        "ground_truth": "The Generator conditions on the input x and the retrieved documents di to produce the final output y, typically using a pretrained transformer model such as T5, BART, or GPT."
    },
    {
        "question": "What is the mathematical formulation of RAG generation?",
        "probe": "Formally, the generation process in Retrieval-Augmented Generation",
        "ground_truth": "RAG models the conditional distribution P(y|x) = sum over d in C of P(y|x,d) * P(d|x), approximated by retrieving the top-k documents."
    },
    {
        "question": "What is query-driven retrieval?",
        "probe": "Query-Driven Retrieval: A prominent strategy",
        "ground_truth": "Query-driven retrieval focuses on refining and structuring user intent before retrieval through decomposition, rewriting, generative reformulation, and structured priors (e.g., RQ-RAG, GMR, RAG-Fusion, KRAGEN)."
    },
    {
        "question": "What is retriever-centric adaptation?",
        "probe": "Retriever-Centric Adaptation: Another line of work",
        "ground_truth": "Retriever-centric adaptation modifies the retriever itself through architectural enhancements or task-specific learning, including Re2G, SimRAG, RankRAG, uRAG, ToolRerank, and SEER."
    },
    {
        "question": "What is granularity-aware retrieval?",
        "probe": "Granularity-Aware Retrieval: This pattern",
        "ground_truth": "Granularity-aware retrieval optimizes the unit of retrieval from full documents to fine-grained segments, exemplified by LongRAG, FILCO, and the Sufficient Context analysis framework."
    },
    {
        "question": "What is faithfulness-aware decoding?",
        "probe": "Faithfulness-Aware Decoding: To reduce hallucinations",
        "ground_truth": "Faithfulness-aware decoding embeds mechanisms for self-reflection, verification, or correction during generation, such as SELF-RAG, SelfMem, and INFO-RAG."
    },
    {
        "question": "What is context compression and utility filtering?",
        "probe": "Context Compression and Utility Filtering: To address context window",
        "ground_truth": "Context compression and utility filtering optimize retrieval inputs into denser or more structured forms to address context window limitations, including FiD-Light, xRAG, RAE, GenRT, and information bottleneck filtering."
    },
    {
        "question": "What is retrieval-guided generation?",
        "probe": "Retrieval-Guided Generation: A third strategy",
        "ground_truth": "Retrieval-guided generation modulates generation based on retrieval metadata, task-specific cues, or agentic decision-making, exemplified by AU-RAG, RAG-Ex, R2AG, and Confidence-Calibrated RAG."
    },
    {
        "question": "What is iterative or multi-round retrieval?",
        "probe": "Iterative or Multi-Round Retrieval: These systems",
        "ground_truth": "Iterative or multi-round retrieval interleaves retrieval and generation across multiple reasoning steps for evidence refinement, including IM-RAG, GenGround, and G-Retriever."
    },
    {
        "question": "What is utility-driven joint optimization?",
        "probe": "Utility-Driven Joint Optimization: Several frameworks",
        "ground_truth": "Utility-driven joint optimization aligns retriever outputs with downstream generation utility through joint objectives or reinforcement learning, including Stochastic RAG, M-RAG, and MedGraphRAG."
    },
    {
        "question": "What is dynamic retrieval triggering?",
        "probe": "Dynamic Retrieval Triggering: A growing class",
        "ground_truth": "Dynamic retrieval triggering controls when and how to retrieve based on generation uncertainty, task complexity, or intermediate outputs, including DRAGIN, FLARE, SELF-ROUTE, AU-RAG, TA-ARE, and CRAG."
    },
    {
        "question": "What is noise-adaptive training?",
        "probe": "Noise-Adaptive Training Objectives: These systems",
        "ground_truth": "Noise-adaptive training makes RAG outputs resilient to degraded or spurious input evidence by training under perturbed, irrelevant, or misleading contexts, such as RAAT and Bottleneck Noise Filtering."
    },
    {
        "question": "What is hallucination-aware decoding?",
        "probe": "Hallucination-Aware Decoding Constraints: To mitigate",
        "ground_truth": "Hallucination-aware decoding introduces decoding-time constraints or architectures to enforce grounding, including RAGTruth benchmarks, executable templates, RAG-Ex, and Confidence-Calibrated RAG."
    },
    {
        "question": "What is adversarial robustness and security in RAG?",
        "probe": "Adversarial Robustness and Security: Emerging work",
        "ground_truth": "Adversarial robustness and security address vulnerabilities where adversarially poisoned passages act as semantic backdoors, as demonstrated by BadRAG and TrojanRAG."
    },
    {
        "question": "What are the five core areas of RAG enhancement?",
        "probe": "five core areas of optimization",
        "ground_truth": "The five core areas of optimization are retrieval, filtering, efficiency, robustness, and reranking."
    },
    {
        "question": "What is adaptive retrieval?",
        "probe": "Adaptive retrieval dynamically adjusts when to retrieve",
        "ground_truth": "Adaptive retrieval dynamically adjusts when to retrieve based on model uncertainty or predictive confidence, using methods like TA-ARE, DRAGIN, and FLARE."
    },
    {
        "question": "What is multi-source retrieval?",
        "probe": "Multi-source retrieval targets adaptability",
        "ground_truth": "Multi-source retrieval targets adaptability across evolving corpora or specialized domains, exemplified by AU-RAG and SimRAG."
    },
    {
        "question": "What is query refinement in RAG retrieval enhancement?",
        "probe": "Query refinement techniques enhance retrieval relevance",
        "ground_truth": "Query refinement modifies ambiguous or underspecified queries to enhance retrieval relevance, using techniques like RQ-RAG and R2AG."
    },
    {
        "question": "What are hybrid and structured retrieval approaches?",
        "probe": "Hybrid and structured retrieval approaches improve coherence",
        "ground_truth": "Hybrid and structured retrieval integrates unstructured and structured sources, including M-RAG, KRAGEN, Dual-Pathway KG-RAG, Graph RAG, Customer Service QA, and Doan et al.'s lightweight hybrid strategy."
    },
    {
        "question": "What are lexical filters in RAG?",
        "probe": "Lexical filters such as FILCO",
        "ground_truth": "Lexical filters such as FILCO apply word overlap and statistical relevance scoring (STRINC and CXMI metrics), removing low-relevance passages and reducing hallucinations by up to 64% while improving EM by +8.6."
    },
    {
        "question": "What is information-theoretic filtering?",
        "probe": "Information-theoretic methods like IB Filtering",
        "ground_truth": "Information-theoretic methods like IB Filtering use the information bottleneck framework to retain only high-utility input features while discarding noise, improving EM by +3.2 with a 2.5% compression ratio."
    },
    {
        "question": "What are self-supervised filtering methods?",
        "probe": "Self-supervised methods like SEER and RAG-Ex",
        "ground_truth": "Self-supervised methods like SEER and RAG-Ex use internal feedback signals to filter noisy retrievals; SEER improves F1 by 13.5% with a 9.25x context length reduction, and RAG-Ex aligns with human-assessed faithfulness 76.9% of the time."
    },
    {
        "question": "What are the three key areas of reranking enhancement?",
        "probe": "adaptive reranking, unified pipelines, and fusion-based reranking",
        "ground_truth": "Reranking enhancement advances across three key areas: adaptive reranking, unified pipelines, and fusion-based reranking."
    },
]

# Find gold chunks for each question via probe
qa_eval_set = []
missing = []

for spec in qa_specs:
    probe = spec["probe"].lower()
    hits = [i for i, c in enumerate(chunks) if probe in c.lower()]
    # Fallback if probe crosses a chunk boundary
    if not hits:
        for cut in (50, 30, 20):
            short_probe = probe[:cut]
            hits = [i for i, c in enumerate(chunks) if short_probe in c.lower()]
            if hits:
                break
    if not hits:
        missing.append(spec["question"])
    qa_eval_set.append({
        "question": spec["question"],
        "ground_truth": spec["ground_truth"],
        "gold_chunks": hits[:3]  # keep up to 3 closest matching chunks
    })

with open("qa_eval_set.json", "w", encoding="utf-8") as f:
    json.dump(qa_eval_set, f, indent=2, ensure_ascii=False)

print(f"\nSaved {len(qa_eval_set)} questions to qa_eval_set.json")
if missing:
    print(f"WARNING: {len(missing)} probes had no chunk match:")
    for m in missing:
        print(f"  - {m}")
else:
    print("All probes matched at least one chunk.")