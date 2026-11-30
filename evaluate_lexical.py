import argparse
import json
from pathlib import Path

from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.evaluation.evaluate import evaluate_retriever, save_results

ROOT = Path(__file__).resolve().parent
K_VALUES = [1, 5, 10, 100]


def load_squad():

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

    return documents, queries, "val"


def load_fiqa():

    corpus = Corpus(
        dataset_name="fiqa",
        base_dir=str(ROOT / "retrieval_data")
    )

    split = corpus.test

    queries = [
        Query(
            split["question"][i],
            id=split["query_id"][i],
            relevant_document_ids=corpus.relevant_ids[
                split["query_id"][i]
            ]
        )
        for i in range(split.num_rows)
    ]

    return corpus.all_documents, queries, "test"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["squad", "fiqa"]
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["tfidf", "bm25"]
    )

    args = parser.parse_args()

    # Load dataset
    if args.dataset == "squad":
        documents, queries, split = load_squad()
    else:
        documents, queries, split = load_fiqa()

    print("Dataset:", args.dataset)
    print("Total queries:", len(queries))

    # Initialize model
    print("Building retrieval index...")

    if args.model == "tfidf":
        model = TFIDF(documents=documents)
        model_name = "TF-IDF"
    else:
        model = BM25(documents=documents)
        model_name = "BM25"

    print("Model:", model_name)
    print("Total passages:", len(model.index.GetDocuments()))

    # Evaluate model
    print("Running evaluation...")

    scores = evaluate_retriever(
        model,
        queries,
        k_values=K_VALUES
    )

    for metric, value in scores.items():
        print(f"{metric}: {value:.6f}")

    # Export results
    results = [{
        "dataset": args.dataset,
        "model": model_name,
        "split": split,
        "n_queries": len(queries),
        **scores
    }]

    save_results(
        results,
        ROOT / "results" /
        f"{args.model}_{args.dataset}_full.csv"
    )


if __name__ == "__main__":
    main()