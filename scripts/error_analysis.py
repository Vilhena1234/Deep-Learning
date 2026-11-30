import csv
import json
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF
from src.data_utils.corpus import Corpus

K = 100
BATCH_SIZE = 16

OUTPUT = ROOT / "results" / "error_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def first_relevant_rank(ranked_ids, relevant):
    for rank, passage_id in enumerate(ranked_ids, start=1):
        if passage_id in relevant:
            return rank

    return 0


def reciprocal_rank(rank):
    return 1 / rank if rank > 0 else 0.0


def load_dpr_rankings(filename, dataset):
    data = load_json(OUTPUT / filename)
    rankings = data["rankings"]
    results = {}

    assert data["k"] == K
    assert set(rankings) == set(dataset["qrels"])

    for query_id, entry in rankings.items():
        relevant = {
            pid
            for pid, score in dataset["qrels"][query_id].items()
            if score > 0
        }

        assert set(entry["relevant"]) == relevant
        assert entry["question"] == dataset["queries"][query_id]

        ranked_ids = entry["ranked_ids"]

        assert len(ranked_ids) == K
        assert len(set(ranked_ids)) == K
        assert all(pid in dataset["corpus"] for pid in ranked_ids)

        results[query_id] = {
            "rank": first_relevant_rank(ranked_ids, relevant),
            "top1": ranked_ids[0],
            "recall_100": (
               len(set(ranked_ids) & relevant) / len(relevant)
               if relevant else 0.0
            ),
        }

    print(f"Validated {data['model']}: {len(results)} queries")

    return results


def evaluate_lexical(model_class, name, dataset, documents):
    print(f"\nBuilding {name} index...", flush=True)

    model = model_class(documents=documents)
    query_ids = list(dataset["qrels"])
    results = {}

    for start in range(0, len(query_ids), BATCH_SIZE):
        batch_ids = query_ids[start:start + BATCH_SIZE]

        questions = [
            dataset["queries"][qid]
            for qid in batch_ids
        ]

        retrieved = model.Lookup(queries=questions, k=K)

        for qid, passages in zip(batch_ids, retrieved):
            ranked_ids = [doc.GetId() for doc in passages]

            assert len(ranked_ids) == K

            relevant = {
                pid
                for pid, score in dataset["qrels"][qid].items()
                if score > 0
            }

            results[qid] = {
                "rank": first_relevant_rank(ranked_ids, relevant),
                "top1": ranked_ids[0],
                "recall_100": (
                               len(set(ranked_ids) & relevant) / len(relevant)
                               if relevant else 0.0
                              ),
            }

        if start % 512 == 0:
            print(
                f"{name}: {len(results)}/{len(query_ids)} queries",
                flush=True,
            )

    assert len(results) == len(query_ids)
    print(f"{name} completed.")

    return results


def print_metrics(name, results):
    ranks = [entry["rank"] for entry in results.values()]

    mrr = sum(reciprocal_rank(r) for r in ranks) / len(ranks)
    precision_1 = sum(r == 1 for r in ranks) / len(ranks)
    recall_100 = (
    sum(entry["recall_100"] for entry in results.values())
    / len(results)
    )

    print(
        f"{name}: "
        f"P@1={precision_1:.6f}, "
        f"R@100={recall_100:.6f}, "
        f"MRR@100={mrr:.6f}"
    )

def load_fiqa_dataset():

    corpus = Corpus(
        dataset_name="fiqa",
        base_dir=str(ROOT / "retrieval_data")
    )

    documents = corpus.all_documents

    corpus_dict = {}

    for entry in documents:
        for text, pid in zip(
            entry["text"], entry["document_id"]
        ):
            corpus_dict[pid] = text

    queries = {}
    qrels = {}

    split = corpus.test

    for i in range(split.num_rows):

        qid = split["query_id"][i]

        queries[qid] = split["question"][i]

        qrels[qid] = {
            pid: 1
            for pid in corpus.relevant_ids[qid]
        }

    dataset = {
        "corpus": corpus_dict,
        "queries": queries,
        "qrels": qrels,
    }

    return dataset, documents


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["squad", "fiqa"],
        default="squad"
    )

    args = parser.parse_args()

    if args.dataset == "squad":

        dataset = load_json(
            ROOT / "data" / "processed" / "squad_dev.json"
        )

        corpus = dataset["corpus"]

        documents = [{
            "text": list(corpus.values()),
            "document_id": list(corpus.keys()),
        }]

        prefix = "squad_dev"

    else:

        dataset, documents = load_fiqa_dataset()

        prefix = "fiqa_test"

    print("Dataset:", args.dataset)
    print("Queries:", len(dataset["qrels"]))
    print("Passages:", len(dataset["corpus"]))

    modernbert = load_dpr_rankings(
        f"{prefix}_modernbert_finetuned.json",
        dataset,
    )

    own_bert = load_dpr_rankings(
        f"{prefix}_own_bert_ep3.json",
        dataset,
    )

    bm25 = evaluate_lexical(
        BM25, "BM25", dataset, documents
    )

    tfidf = evaluate_lexical(
        TFIDF, "TF-IDF", dataset, documents
    )

    models = {
        "bm25": bm25,
        "tfidf": tfidf,
        "modernbert": modernbert,
        "own_bert": own_bert,
    }

    rows = []

    for qid in dataset["qrels"]:
        row = {
            "query_id": qid,
            "question": dataset["queries"][qid],
            "relevant_ids": "|".join(
                pid
                for pid, score in dataset["qrels"][qid].items()
                if score > 0
            ),
        }

        for name, results in models.items():
            entry = results[qid]

            row[f"{name}_rank"] = entry["rank"]
            row[f"{name}_rr"] = reciprocal_rank(entry["rank"])
            row[f"{name}_top1"] = entry["top1"]

        row["bm25_vs_modernbert"] = (
            row["bm25_rr"] - row["modernbert_rr"]
        )

        row["bm25_vs_tfidf"] = (
            row["bm25_rr"] - row["tfidf_rr"]
        )

        rows.append(row)

    output_file = OUTPUT / f"{args.dataset}_query_comparison.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nMETRIC VERIFICATION")

    for name, results in models.items():
        print_metrics(name, results)

    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()