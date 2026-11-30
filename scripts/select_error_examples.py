import argparse
import csv
import json
import random
from pathlib import Path

from error_analysis import load_fiqa_dataset

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "error_analysis"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    choices=["squad", "fiqa"],
    default="squad"
)

args = parser.parse_args()

with open(
    OUTPUT / f"{args.dataset}_query_comparison.csv",
    encoding="utf-8"
) as file:
    rows = list(csv.DictReader(file))

if args.dataset == "squad":

    with open(
        ROOT / "data/processed/squad_dev.json",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

else:
    dataset, _ = load_fiqa_dataset()

corpus = dataset["corpus"]


def select_examples(winner, loser, n=5):

    candidates = []

    for row in rows:

        winning_rank = int(row[f"{winner}_rank"])
        losing_rank = int(row[f"{loser}_rank"])

        if winning_rank == 1 and (
            losing_rank >= 5 or losing_rank == 0
        ):
            candidates.append(row)

    random.Random(37).shuffle(candidates)

    selected = []
    used_passages = set()

    for row in candidates:

        relevant = set(row["relevant_ids"].split("|"))
        winning_id = row[f"{winner}_top1"]

        if relevant & used_passages:
            continue

        assert winning_id in relevant

        selected.append(row)
        used_passages.update(relevant)

        if len(selected) == n:
            break

    return selected


def write_examples(file, winner, loser):

    examples = select_examples(winner, loser)

    print(
        f"\n{winner.upper()} OUTPERFORMS {loser.upper()}",
        file=file
    )

    for i, row in enumerate(examples, start=1):

        correct_id = row[f"{winner}_top1"]
        incorrect_id = row[f"{loser}_top1"]

        print("\n" + "=" * 70, file=file)
        print(f"Example {i}", file=file)
        print("Query ID:", row["query_id"], file=file)
        print("Question:", row["question"], file=file)
        print("Relevant IDs:", row["relevant_ids"], file=file)

        print("BM25 rank:", row["bm25_rank"], file=file)
        print("TF-IDF rank:", row["tfidf_rank"], file=file)
        print("ModernBERT rank:", row["modernbert_rank"], file=file)
        print("Own BERT rank:", row["own_bert_rank"], file=file)

        print("\nRelevant passage retrieved by winner:", file=file)
        print(corpus[correct_id], file=file)

        print(f"\n{loser} top-ranked passage:", file=file)
        print(corpus[incorrect_id], file=file)

    print(f"Selected {len(examples)} examples: {winner} vs {loser}")


output_file = OUTPUT / f"{args.dataset}_error_examples.txt"

with open(output_file, "w", encoding="utf-8") as file:

    write_examples(file, "bm25", "modernbert")
    write_examples(file, "modernbert", "bm25")

print("Examples saved to:", output_file)