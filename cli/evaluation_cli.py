import argparse
import json
import os
from lib.utils import PROJECT_ROOT
from lib.hybrid_search import rrf_search_command

EVALUATION_PATH = os.path.join(PROJECT_ROOT, "data", "golden_dataset.json")

def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    with open(EVALUATION_PATH, "r") as f:
        data = json.load(f)
    print("k=",limit)
    for test in data["test_cases"]:
        result = rrf_search_command(test["query"], 60, limit)
        countp = 0
        titles = []
        for _, res in result.items():
            titles.append(res["document"]["title"])
            if res["document"]["title"] in test["relevant_docs"]:
                countp += 1
        countr = 0
        for doc in test["relevant_docs"]:
            if doc in titles:
                countr += 1
        precision = countp / limit
        recall = countr / len(test["relevant_docs"])
        if precision + recall == 0.0:
            f1_score = 0.0
        else:
            f1_score = 2 * (precision * recall) / (precision + recall)
        print()
        print(f"""
- Query: {test["query"]}
    - Precision@{limit}: {precision:.4f}
    - Recall@{limit}: {recall:.4f}
    - F1 Score: {f1_score:.4f}
    - Retrieved: {titles}
    - Relevant: {test["relevant_docs"]}
        """)


if __name__ == "__main__":
    main()
