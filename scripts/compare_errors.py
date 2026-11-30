import argparse
import csv
from pathlib import Path
from collections import Counter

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

comparisons = [
    ("bm25", "modernbert"),
    ("bm25", "own_bert"),
    ("bm25", "tfidf"),
    ("modernbert", "own_bert"),
]

summary = []

print("Dataset:", args.dataset)
print("Total queries:", len(rows))

for model_a, model_b in comparisons:

    counts = Counter()

    for row in rows:
        a = float(row[f"{model_a}_rr"])
        b = float(row[f"{model_b}_rr"])

        if a > b:
            counts["wins"] += 1
        elif a < b:
            counts["losses"] += 1
        else:
            counts["ties"] += 1

    print(f"\n{model_a} vs {model_b}")

    result = {
        "model_a": model_a,
        "model_b": model_b,
        "total_queries": len(rows),
    }

    for label in ["wins", "losses", "ties"]:
        count = counts[label]
        percentage = 100 * count / len(rows)

        print(f"{label}: {count} ({percentage:.2f}%)")

        result[label] = count
        result[f"{label}_percent"] = round(percentage, 2)

    summary.append(result)

output_file = OUTPUT / f"{args.dataset}_error_summary.csv"

with open(
    output_file, "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=summary[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nSaved:", output_file)