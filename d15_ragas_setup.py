import os
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# Configure Groq as the judge LLM (OpenAI-compatible endpoint)
groq_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
)

# Configure embeddings (local, same model as your pipeline)
hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Minimal 2-sample dataset
data = {
    "question": [
        "What is retrieval-augmented generation?",
        "What are the three modules of a RAG system?",
    ],
    "answer": [
        "RAG is a paradigm that enhances LLMs by conditioning generation on external evidence retrieved at inference time.",
        "A RAG system consists of a Query Encoder, a Retriever, and a Generator.",
    ],
    "contexts": [
        [
            "Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm to enhance large language models by conditioning generation on external evidence retrieved at inference time.",
            "RAG addresses critical limitations of parametric knowledge storage such as factual inconsistency and domain inflexibility.",
        ],
        [
            "At a high level, a RAG system consists of three modules: Query Encoder, Retriever, and Generator.",
            "The Query Encoder encodes the input into a query representation used to retrieve relevant documents.",
        ],
    ],
    "ground_truth": [
        "RAG is a framework that augments LLMs with external knowledge access via document retrieval.",
        "The three modules are the Query Encoder, the Retriever, and the Generator.",
    ],
}

dataset = Dataset.from_dict(data)

print("Running RAGAS evaluation (this calls Groq LLM multiple times)...")

result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=groq_llm,
    embeddings=hf_embeddings,
)

print("\n=== RAGAS Results ===")
print(result)