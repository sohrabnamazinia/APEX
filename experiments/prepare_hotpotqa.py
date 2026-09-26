"""Build the question-answering task file from the HotpotQA distractor dev set.

Each task holds one question and its ten documents; the answer is stored alongside but is never
shown to the workflow. The file written here is the task set of the question-answering workflow
(data/hotpotqa/workflow.json).

Usage:
    python -m experiments.prepare_hotpotqa --parquet data/hotpotqa/validation.parquet \
        --out data/hotpotqa/tasks.jsonl
"""
from __future__ import annotations

import argparse
import json
import random

import pyarrow.parquet as pq

HEADER = ("Question-Answering Task:\n\nAnswer the question below using only the documents provided. "
          "The answer is a short span: a name, a date, a number, or yes/no.\n\n")


def build(parquet: str, out: str, n: int = 164, seed: int = 2027) -> None:
    rows = pq.read_table(parquet).to_pylist()
    picked = random.Random(seed).sample(rows, n)
    with open(out, "w") as fh:
        for i, x in enumerate(picked):
            docs = "\n\n".join(f"[{k + 1}] {title}\n{''.join(sents).strip()}"
                               for k, (title, sents) in enumerate(zip(x["context"]["title"],
                                                                      x["context"]["sentences"])))
            content = HEADER + f"QUESTION: {x['question']}\n\nDOCUMENTS:\n{docs}"
            fh.write(json.dumps({"task_id": i, "name": f"HotpotQA/{x['id']}", "content": content,
                                 "answer": x["answer"], "type": x["type"],
                                 "level": x["level"]}) + "\n")
    print(f"{n} tasks -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default="data/hotpotqa/tasks.jsonl")
    ap.add_argument("--n", type=int, default=164)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    build(a.parquet, a.out, a.n, a.seed)
