import os

# Disable RAGAS telemetry BEFORE importing ragas
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["RAGAS_ANALYTICS_ENABLED"] = "false"
os.environ["RAGAS_TELEMETRY_ENABLED"] = "false"
os.environ["DO_NOT_TRACK"] = "1"

import json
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
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- 1. Load all 30 cached dense outputs ---
with open("baseline_raw.json", "r", encoding="utf-8") as f:
    raw_outputs = json.load(f)

valid_outputs = [r for r in raw_outputs if r.get("answer") and r.get("contexts")]
print(f"Loaded {len(valid_outputs)} valid dense outputs (full 30-question set)")

data = {
    "question": [r["question"] for r in valid_outputs],
    "answer": [r["answer"] for r in valid_outputs],
    "contexts": [r["contexts"] for r in valid_outputs],
    "ground_truth": [r["ground_truth"] for r in valid_outputs],
}
dataset = Dataset.from_dict(data)

# --- 2. Groq judge + local embeddings ---
groq_llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0,
    timeout=180,
    max_retries=1,
)
hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Groq only accepts n=1
ar_metric = AnswerRelevancy(llm=groq_llm, embeddings=hf_embeddings, strictness=1)
ar_metric.n = 1

run_config = RunConfig(max_workers=1, timeout=180)

# --- 3. Load saved progress if it exists ---
scores_path = "baseline_ragas_scores.json"
if os.path.exists(scores_path):
    with open(scores_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    print("Loaded existing progress:", summary.get("scores", {}))
else:
    summary = {
        "mode": "dense",
        "judge_model": "openai/gpt-oss-120b (Groq)",
        "generator_model": "openai/gpt-oss-120b (Groq)",
        "n_questions": len(valid_outputs),
        "scores": {},
    }

# --- 4. Choose which 2 metrics to run in this session ---
# Session 1: faithfulness, context_recall
# Session 2: context_precision, answer_relevancy
# (Change this list to the next 2 after Session 1 finishes and you wait for reset)
METRICS_THIS_SESSION = [
    ("faithfulness", faithfulness),
    ("context_recall", context_recall),
    # To run the other 2 later, swap the list above to:
    # ("context_precision", context_precision),
    # ("answer_relevancy", ar_metric),
]

for name, metric in METRICS_THIS_SESSION:
    if name in summary["scores"]:
        print(f"Skipping {name} (already saved: {summary['scores'][name]:.4f})")
        continue

    print(f"\n--- Running {name} on {len(valid_outputs)} questions ---")
    try:
        res = evaluate(
            dataset=dataset,
            metrics=[metric],
            llm=groq_llm,
            embeddings=hf_embeddings,
            run_config=run_config,
        )
        val = float(res[name])
        summary["scores"][name] = val
        print(f"{name}: {val:.4f}")

        # Save after every metric so nothing is ever lost
        with open(scores_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved progress to {scores_path}")
    except Exception as e:
        print(f"Failed {name}: {e}")
        print("Stopping this session. Re-run after Groq RPD resets to resume.")
        break

print("\n=== Current Baseline RAGAS Scores ===")
print(json.dumps(summary["scores"], indent=2))