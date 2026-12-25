import json

with open("eval_set.json", "r", encoding="utf-8") as f:
    eval_set = json.load(f)

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Total questions: {len(eval_set)}")
print(f"Total chunks: {len(chunks)}")

errors = 0
for i, item in enumerate(eval_set):
    q = item["question"]
    gold = item["gold_chunks"]
    for idx in gold:
        if idx < 0 or idx >= len(chunks):
            print(f"ERROR: question {i} has invalid chunk index {idx}")
            errors += 1
    print(f"Q{i}: {q[:65]}... -> chunks {gold}")

print(f"\nValidation complete. Errors: {errors}")