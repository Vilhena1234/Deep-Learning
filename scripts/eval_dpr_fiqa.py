import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data_utils.corpus import Corpus  
from src.data_utils.query import Query  
from src.evaluation.evaluate import evaluate_retriever 
from src.retrievers.dense import DenseRetriever 

KS = (1, 5, 10, 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name or checkpoint folder")
    parser.add_argument("--name", required=True, help="row name in the CSV")
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls", "max"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, help="use only this many questions (for testing)")
    parser.add_argument("--out", default=str(ROOT / "results" / "dpr_fiqa_full.csv"))
    args = parser.parse_args()

    corpus = Corpus(dataset_name="fiqa", base_dir=str(ROOT / "retrieval_data"))
    split = {"train": corpus.train, "val": corpus.val, "test": corpus.test}[args.split]
    queries = [Query(split["question"][i], id=split["query_id"][i],
                     relevant_document_ids=corpus.relevant_ids[split["query_id"][i]])
               for i in range(split.num_rows)]
    if args.limit is not None:
        queries = queries[:args.limit]

    retriever = DenseRetriever(corpus.all_documents, args.model, pooling_type=args.pooling,
                               vectors_path=ROOT / "index" / f"{args.name}_fiqa.pt")

    row = {"dataset": "fiqa", "model": args.name, "split": args.split, "n_queries": len(queries)}
    row |= evaluate_retriever(retriever, queries, KS)
    print(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
