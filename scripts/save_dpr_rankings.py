import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.retrievers.dense import DenseRetriever  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="exactly the text used when the vectors were saved")
    parser.add_argument("--name", required=True, help="vector file name in index/, without .pt")
    parser.add_argument("--k", type=int, default=100, help="how many passages to keep per question")
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args()

    with (ROOT / "data" / "processed" / "squad_dev.json").open(encoding="utf-8") as file:
        dataset = json.load(file)
    corpus = dataset["corpus"]
    documents = [{"text": list(corpus.values()), "document_id": list(corpus.keys())}]
    retriever = DenseRetriever(documents, args.model, vectors_path=ROOT / "index" / f"{args.name}.pt")
    doc_ids = retriever.DocumentIds()

    question_ids = list(dataset["qrels"])
    results = retriever.TopK([dataset["queries"][q] for q in question_ids], k=args.k)

    rankings = {}
    reciprocal_ranks = []
    for q, ranked in zip(question_ids, results):
        relevant = [d for d, value in dataset["qrels"][q].items() if value > 0]
        ranked_ids = [doc_ids[j] for j, _ in ranked]
        first = next((r + 1 for r, d in enumerate(ranked_ids) if d in relevant), None)
        reciprocal_ranks.append(0.0 if first is None else 1 / first)
        rankings[q] = {
            "question": dataset["queries"][q],
            "relevant": relevant,
            "first_correct_rank": first,
            "ranked_ids": ranked_ids,
            "scores": [round(score, 4) for _, score in ranked],
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        json.dump({"model": args.name, "k": args.k, "rankings": rankings}, file)
    print(f"{len(rankings)} questions written to {out}")
    print(f"MRR check: {sum(reciprocal_ranks) / len(reciprocal_ranks):.4f}")


if __name__ == "__main__":
    main()