"""
RAG Pipeline: PDF -> chunks -> embeddings -> ChromaDB -> grounded answer.
"""
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader

load_dotenv()

# --- Constants ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
COLLECTION_NAME = "rag_docs"
CHROMA_PATH = "chroma_db"


def extract_pdf_text(pdf_path):
    """Read a PDF and return its full text."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


def ingest(pdf_path, reset=False):
    """
    Ingest a PDF: extract -> chunk -> embed -> store in ChromaDB.
    If reset=True, drop the collection first.
    """
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Deleted existing collection.")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() > 0:
        print(f"Collection already has {collection.count()} items; skipping ingest.")
        return collection

    text = extract_pdf_text(pdf_path)
    chunks = chunk_text(text)
    print(f"Extracted {len(text)} chars, {len(chunks)} chunks.")

    embeddings = model.encode(chunks, show_progress_bar=True)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings.tolist(),
        documents=chunks,
        metadatas=[{"source": pdf_path, "chunk_index": i} for i in range(len(chunks))],
    )
    print(f"Ingested {collection.count()} chunks into ChromaDB.")
    return collection


def query(question, k=3):
    """Retrieve top-k chunks and generate a grounded answer."""
    embed_model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    q_vec = embed_model.encode(question).tolist()
    results = collection.query(query_embeddings=[q_vec], n_results=k)
    chunks = results["documents"][0]
    distances = results["distances"][0]

    context = "\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(chunks))
    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the context does not contain the answer, "
        "say 'I cannot answer this based on the provided documents.' "
        "Cite chunk numbers like [Chunk N]."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    llm = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )
    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "chunks": chunks,
        "distances": distances,
        "usage": {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        },
    }


if __name__ == "__main__":
    # Ingest sample.pdf if not already done
    ingest("sample.pdf")

    # Ask a question
    result = query("What is retrieval-augmented generation?")
    print(f"\n{'='*60}\nANSWER:\n{result['answer']}\n{'='*60}")
    print(f"Tokens: in={result['usage']['input']}, out={result['usage']['output']}")