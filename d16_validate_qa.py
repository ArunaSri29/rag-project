import json

with open("qa_eval_set.json", "r", encoding="utf-8") as f:
    qa = json.load(f)

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Total QA entries: {len(qa)}")
print(f"Total chunks: {len(chunks)}")

errors = 0
for i, item in enumerate(qa):
    if not item["question"] or not item["ground_truth"]:
        print(f"ERROR: entry {i} missing question or ground_truth")
        errors += 1
    if not item["gold_chunks"]:
        print(f"WARNING: entry {i} has no gold_chunks: {item['question'][:50]}")
    for idx in item["gold_chunks"]:
        if idx < 0 or idx >= len(chunks):
            print(f"ERROR: entry {i} invalid chunk index {idx}")
            errors += 1
    print(f"Q{i:02d}: {item['question'][:60]} -> {item['gold_chunks']}")

print(f"\nValidation complete. Errors: {errors}")