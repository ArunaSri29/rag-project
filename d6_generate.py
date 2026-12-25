import os
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

# --- Setup clients ---
llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_collection(name="rag_docs")


def retrieve(query, k=3):
    """Return top-k chunks for the query."""
    query_vec = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=k)
    return results["documents"][0], results["distances"][0]


def build_prompt(query, chunks):
    """Format retrieved chunks + question into a prompt."""
    context = "\n\n".join(
        f"[Chunk {i+1}]\n{chunk}" for i, chunk in enumerate(chunks)
    )

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the context does not contain the answer, "
        "say 'I cannot answer this based on the provided documents.' "
        "Cite the chunk numbers you used in the form [Chunk N]."
    )

    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    return system_prompt, user_prompt


def answer(query, k=3):
    """Full RAG: retrieve -> build prompt -> call LLM -> return answer."""
    chunks, distances = retrieve(query, k=k)
    system_prompt, user_prompt = build_prompt(query, chunks)

    response = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "chunks": chunks,
        "distances": distances,
        "usage": response.usage,
    }


if __name__ == "__main__":
    queries = [
        "What is retrieval-augmented generation?",
        "What evaluation metrics are used?",
        "What are the limitations of this approach?",
        "What is the population of Mars?",
    ]

    for query in queries:
        result = answer(query)
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'-'*60}")
        print(result["answer"])
        print(f"\nToken usage: input {result['usage'].prompt_tokens}, "
              f"output {result['usage'].completion_tokens}")