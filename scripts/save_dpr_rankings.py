import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.retrievers.dense import DenseRetriever  # noqa: E402


def load_squad(name):
    with (ROOT / "data" / "processed" / "squad_dev.json").open(encoding="utf-8") as file:
        dataset = json.load(file)
    corpus = dataset["corpus"]
    documents = [{"text": list(corpus.values()), "document_id": list(corpus.keys())}]
    questions = {q: dataset["queries"][q] for q in dataset["qrels"]}
    relevant = {q: [d for d, value in dataset["qrels"][q].items() if value > 0] for q in questions}
    return documents, questions, relevant, ROOT / "index" / f"{name}.pt"


def load_fiqa(name):
    from src.data_utils.corpus import Corpus  # needs the datasets library (HPC only)
    corpus = Corpus(dataset_name="fiqa", base_dir=str(ROOT / "retrieval_data"))
    test = corpus.test
    questions = dict(zip(test["query_id"], test["question"]))
    relevant = {q: corpus.relevant_ids[q] for q in questions}
    return corpus.all_documents, questions, relevant, ROOT / "index" / f"{name}_fiqa.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="squad", choices=["squad", "fiqa"])
    parser.add_argument("--model", required=True, help="exactly the text used when the vectors were saved")
    parser.add_argument("--name", required=True, help="vector file name in index/, without .pt or _fiqa.pt")
    parser.add_argument("--k", type=int, default=100, help="how many passages to keep per question")
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args()

    loader = load_squad if args.dataset == "squad" else load_fiqa
    documents, questions, relevant, vectors_path = loader(args.name)
    retriever = DenseRetriever(documents, args.model, vectors_path=vectors_path)
    doc_ids = retriever.DocumentIds()

    question_ids = list(questions)
    results = retriever.TopK([questions[q] for q in question_ids], k=args.k)

    rankings = {}
    reciprocal_ranks = []
    for q, ranked in zip(question_ids, results):
        ranked_ids = [doc_ids[j] for j, _ in ranked]
        correct_ranks = [r + 1 for r, d in enumerate(ranked_ids) if d in relevant[q]]
        first = correct_ranks[0] if correct_ranks else None
        reciprocal_ranks.append(0.0 if first is None else 1 / first)
        rankings[q] = {
            "question": questions[q],
            "relevant": relevant[q],
            "first_correct_rank": first,
            "correct_ranks": correct_ranks,
            "ranked_ids": ranked_ids,
            "scores": [round(score, 4) for _, score in ranked],
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        json.dump({"dataset": args.dataset, "model": args.name, "k": args.k, "rankings": rankings}, file)
    print(f"{len(rankings)} questions written to {out}")
    print(f"MRR check: {sum(reciprocal_ranks) / len(reciprocal_ranks):.4f}")


if __name__ == "__main__":
    main()