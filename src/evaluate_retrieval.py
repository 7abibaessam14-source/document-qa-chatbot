"""Measures how often the retriever finds the passage that contains the answer.

10 questions written by hand about the two documents in docs/. A question counts as a hit when one of the top-k
passages contains the expected keyword (the fact that answers it). Reports hit@1 and hit@3.

Run: py src/evaluate_retrieval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag import Retriever, load_folder  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# (question, expected file, keyword that must be inside the retrieved passage)
EVAL_SET = [
    ("What dataset is used for churn prediction?", "churn_prediction.md", "IBM Telco"),
    ("Which models were compared with cross-validation?", "churn_prediction.md", "Random Forest"),
    ("What is the ROC-AUC on the unseen test set?", "churn_prediction.md", "0.844"),
    ("What drives customers to churn the most?", "churn_prediction.md", "Month-to-month"),
    ("How is the blank TotalCharges value cleaned?", "churn_prediction.md", "brand-new customers"),
    ("What are the risk levels returned by the API?", "churn_api.md", "medium"),
    ("What status code does invalid input return?", "churn_api.md", "422"),
    ("How do I run the API with Docker?", "churn_api.md", "docker build"),
    ("Why are the dependency versions pinned?", "churn_api.md", "pickled"),
    ("Does the API have authentication?", "churn_api.md", "authentication"),
]


def evaluate(folder: Path = ROOT / "docs", k: int = 3) -> dict:
    retriever = Retriever(load_folder(folder))
    hit1 = hitk = 0
    misses = []
    for question, file, keyword in EVAL_SET:
        hits = retriever.search(question, k)
        ok = [h.source == file and keyword.lower() in h.text.lower() for h, _ in hits]
        hit1 += bool(ok and ok[0])
        hitk += any(ok)
        if not any(ok):
            misses.append(question)
    n = len(EVAL_SET)
    return {"questions": n, "hit@1": round(hit1 / n, 2), f"hit@{k}": round(hitk / n, 2), "misses": misses}


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
    (ROOT / "retrieval_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
