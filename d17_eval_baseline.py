import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["RAGAS_ANALYTICS_ENABLED"] = "false"
os.environ["RAGAS_TELEMETRY_ENABLED"] = "false"
os.environ["DO_NOT_TRACK"] = "1"

import json
import math
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate, RunConfig
from ragas.metrics import (
    faithfulness,
    AnswerRelevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# --- 1. Load all 30 cached dense outputs ---
with open("baseline_raw.json", "r", encoding="utf-8") as f:
    raw_outputs = json.load(f)

all_valid = [r for r in raw_outputs if r.get("answer") and r.get("contexts")]
print(f"Total valid dense outputs available: {len(all_valid)}")

# --- 2. Batch configuration (CHANGE THIS EACH RUN) ---
# Batch 0: indices 0..9   (questions 1-10)
# Batch 1: indices 10..19 (questions 11-20)
# Batch 2: indices 20..29 (questions 21-30)
BATCH_INDEX = 0
BATCH_SIZE = 10

start = BATCH_INDEX * BATCH_SIZE
end = start + BATCH_SIZE
batch = all_valid[start:end]
print(f"Running BATCH {BATCH_INDEX}: questions {start+1} to {end} ({len(batch)} questions)")

data = {
    "question": [r["question"] for r in batch],
    "answer": [r["answer"] for r in batch],
    "contexts": [r["contexts"] for r in batch],
    "ground_truth": [r["ground_truth"] for r in batch],
}
dataset = Dataset.from_dict(data)

# --- 3. Groq judge + local embeddings ---
groq_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
    timeout=180,
    max_retries=1,
)
hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

ar_metric = AnswerRelevancy(llm=groq_llm, embeddings=hf_embeddings, strictness=1)
ar_metric.n = 1

run_config = RunConfig(max_workers=1, timeout=180)

# --- 4. Load checkpoint file ---
checkpoint_path = "baseline_ragas_checkpoint.json"
if os.path.exists(checkpoint_path):
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        checkpoint = json.load(f)
    print("Loaded existing checkpoint:", checkpoint.get("batches_done", {}))
else:
    checkpoint = {
        "mode": "dense",
        "judge_model": "openai/gpt-oss-120b (Groq)",
        "generator_model": "openai/gpt-oss-120b (Groq)",
        "n_questions": len(all_valid),
        "batches_done": {},   # key: "batch_0_faithfulness" -> float
    }

# --- 5. Metrics for this batch ---
METRICS_THIS_SESSION = [
    ("faithfulness", faithfulness),
    ("context_recall", context_recall),
]

for name, metric in METRICS_THIS_SESSION:
    key = f"batch_{BATCH_INDEX}_{name}"
    if key in checkpoint["batches_done"]:
        print(f"Skipping {key} (already saved: {checkpoint['batches_done'][key]:.4f})")
        continue

    print(f"\n--- Running {key} on {len(batch)} questions ---")
    try:
        res = evaluate(
            dataset=dataset,
            metrics=[metric],
            llm=groq_llm,
            embeddings=hf_embeddings,
            run_config=run_config,
        )

        raw_val = res[name]
        if isinstance(raw_val, list):
            clean = [
                float(x)
                for x in raw_val
                if x is not None and not (isinstance(x, float) and math.isnan(x))
            ]
            val = sum(clean) / len(clean) if clean else 0.0
        else:
            val = float(raw_val)

        checkpoint["batches_done"][key] = round(val, 4)
        print(f"{key}: {val:.4f}")

        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2)
        print(f"Saved progress to {checkpoint_path}")

    except Exception as e:
        print(f"Failed {key}: {e}")
        print("Stopping. Re-run after Groq RPD resets to resume.")
        break

print("\n=== Checkpoint Progress ===")
print(json.dumps(checkpoint["batches_done"], indent=2))