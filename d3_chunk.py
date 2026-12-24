import json


def chunk_text(text, chunk_size=500, chunk_overlap=50):
    """
    Split text into overlapping chunks.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - chunk_overlap
    return chunks


# Load extracted text
with open("extracted.txt", "r", encoding="utf-8") as f:
    text = f.read()

print(f"Total characters: {len(text)}")

# Compare configurations
configs = [
    (256, 25),
    (500, 50),
    (1024, 100),
]

for size, overlap in configs:
    chunks = chunk_text(text, chunk_size=size, chunk_overlap=overlap)
    print(f"chunk_size={size}, overlap={overlap} -> {len(chunks)} chunks")

# Use the 500/50 config for the actual chunks we save
chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)

print(f"\nUsing chunk_size=500, overlap=50 -> {len(chunks)} chunks")
print(f"\n--- Chunk 0 (first 200 chars) ---")
print(chunks[0][:200])
print(f"\n--- Chunk 1 (first 200 chars) ---")
print(chunks[1][:200])
print(f"\n--- Last chunk ---")
print(chunks[-1][:200])

# Verify overlap
overlap_check = chunks[0][-50:] == chunks[1][:50]
print(f"\nOverlap correct: {overlap_check}")

# Save chunks
with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"Saved {len(chunks)} chunks to chunks.json")