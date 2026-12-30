"""Build a BM25 index from a subset of Wikimedia Structured Wikipedia."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .corpus import _keep_random, clean, load_corpus
from .data import read_jsonl
from .retrieval import Retriever


SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')


def build_index(shards, reference_corpus, output_dir, extra_pages, n_pages=5):
    import pyarrow.parquet as pq

    wanted = {row["page"] for row in read_jsonl(reference_corpus)}
    wanted.update(title.replace(" ", "_") for title in extra_pages)
    indexed = set()
    first_new_date = datetime(2017, 7, 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        corpus_path = Path(staging) / "corpus.jsonl"
        with corpus_path.open("w", encoding="utf-8") as corpus:
            for shard in shards:
                parquet_file = pq.ParquetFile(shard)
                for batch in parquet_file.iter_batches(
                    columns=["name", "date_created", "abstract"], batch_size=8192
                ):
                    names, dates, abstracts = batch.columns
                    for index, title in enumerate(names.to_pylist()):
                        if not title:
                            continue
                        page = title.replace(" ", "_")
                        if page in indexed:
                            continue
                        if page not in wanted:
                            if not _keep_random(page, 4000):
                                continue
                            created = dates[index].as_py()
                            if created is None or created < first_new_date:
                                continue
                        abstract = clean(abstracts[index].as_py() or "")
                        if not abstract:
                            continue
                        for number, text in enumerate(SENTENCE_BOUNDARY.split(abstract)[:12]):
                            row = {"id": f"{page}::{number}", "page": page,
                                   "sent": number, "text": text}
                            corpus.write(json.dumps(row, ensure_ascii=False) + "\n")
                        indexed.add(page)
                print(f"Read {shard.name}. Selected {len(indexed):,} pages so far.", flush=True)

        sentences, pages = load_corpus(corpus_path)
        if not sentences:
            raise ValueError("The snapshot contained no usable sentences for the selected pages.")
        retriever_path = Path(staging) / "retriever.pkl"
        Retriever(sentences, pages, n_pages=n_pages).save(retriever_path)
        corpus_path.replace(output_dir / "corpus.jsonl")
        retriever_path.replace(output_dir / "retriever.pkl")
        print(f"Indexed {len(sentences):,} sentences across {len(pages):,} pages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, help="Directory with English Wikipedia Parquet shards")
    parser.add_argument("reference_corpus", type=Path, help="Existing FEVER corpus JSONL")
    parser.add_argument("output_dir", type=Path, help="Directory for the new corpus and BM25 index")
    parser.add_argument("--page", action="append", default=[], help="Additional article title to include")
    args = parser.parse_args()
    shards = sorted(args.shards.glob("*.parquet"))
    if not shards:
        parser.error(f"no Parquet shards in {args.shards}")
    build_index(shards, args.reference_corpus, args.output_dir, args.page)


if __name__ == "__main__":
    main()
