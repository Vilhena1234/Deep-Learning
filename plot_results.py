import csv
from pathlib import Path
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

K_VALUES = [1, 5, 10, 100]

MODEL_NAMES = {
    "RandomRetriever": "Random",
    "TF-IDF": "TF-IDF",
    "BM25": "BM25",
    "own_bert_pretrained": "Own BERT (0 ep.)",
    "own_bert_ep1": "Own BERT (1 ep.)",
    "own_bert_ep3": "Own BERT (3 ep.)",
    "modernbert_1epoch": "ModernBERT (1 ep.)",
    "modernbert_finetuned": "ModernBERT (3 ep.)"
}

MODEL_ORDER = list(MODEL_NAMES)


def load_results():
    results = []

    for file in sorted(RESULTS_DIR.glob("*_full.csv")):
        with file.open("r", encoding="utf-8") as f:
            results.extend(csv.DictReader(f))

    return results


def plot_metric(rows, dataset, metric):
    plt.figure(figsize=(6, 4))

    for row in rows:
        values = [
            float(row[f"{metric}@{k}"])
            for k in K_VALUES
        ]

        plt.plot(
            K_VALUES,
            values,
            marker="o",
            markersize=4,
            label=MODEL_NAMES[row["model"]]
        )

    plt.xscale("log")
    plt.xticks(K_VALUES, K_VALUES)
    plt.xlabel("k")
    plt.ylabel(metric.capitalize())
    plt.ylim(bottom=0)

    dataset_name = "SQuAD" if dataset == "squad" else "FiQA"

    plt.title(f"{dataset_name} - {metric.capitalize()}@k")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{dataset}_{metric}.png",
        dpi=300
    )

    plt.savefig(
        FIGURES_DIR / f"{dataset}_{metric}.pdf",
        bbox_inches="tight"
    )

    plt.close()


def plot_mrr(rows, dataset):
    models = [MODEL_NAMES[row["model"]] for row in rows]
    values = [float(row["mrr"]) for row in rows]

    plt.figure(figsize=(6, 4))

    bars = plt.barh(models, values)

    plt.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    plt.xlim(0, 1)
    plt.gca().invert_yaxis()

    dataset_name = "SQuAD" if dataset == "squad" else "FiQA"

    plt.xlabel("MRR@100")
    plt.title(f"{dataset_name} - MRR Comparison")
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{dataset}_mrr.png",
        dpi=300
    )

    plt.savefig(
        FIGURES_DIR / f"{dataset}_mrr.pdf",
        bbox_inches="tight"
    )

    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = load_results()

    for dataset, split in [("fiqa", "test"), ("squad", "val")]:

        rows = [
            row for row in results
            if row["dataset"].lower() == dataset
            and row["split"] == split
        ]

        if not rows:
            print(f"No results found for {dataset}")
            continue

        rows.sort(key=lambda row: MODEL_ORDER.index(row["model"]))

        plot_metric(rows, dataset, "precision")
        plot_metric(rows, dataset, "recall")
        plot_mrr(rows, dataset)

    print(f"Figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()