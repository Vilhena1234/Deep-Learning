import json
from pathlib import Path

from src.data_utils.query import Query
from src.retrievers.random_retriever import RandomRetriever
from src.evaluation.evaluate import evaluate_retriever, save_results

ROOT = Path(__file__).resolve().parent


def main():

    with (ROOT / "data/processed/squad_dev.json").open(
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    corpus = dataset["corpus"]

    documents = [{
        "text": list(corpus.values()),
        "document_id": list(corpus.keys())
    }]

    queries = [
        Query(
            dataset["queries"][q],
            id=q,
            relevant_document_ids=[
                p for p, v in rel.items() if v > 0
            ]
        )
        for q, rel in dataset["qrels"].items()
    ]

    print("Total queries:", len(queries))
    print("Total passages:", len(corpus))

    model = RandomRetriever(documents=documents, seed=42)

    scores = evaluate_retriever(
        model, queries, k_values=[1, 5, 10, 100]
    )

    for metric, value in scores.items():
        print(f"{metric}: {value:.6f}")

    results = [{
        "dataset": "squad",
        "model": "RandomRetriever",
        "split": "val",
        "n_queries": len(queries),
        **scores
    }]

    save_results(
        results,
        ROOT / "results/random_squad_full.csv"
    )


if __name__ == "__main__":
    main()