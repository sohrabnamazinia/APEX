"""Build a blind labelling sheet for the aspect judge, and score annotators' labels against it.

Two commands:

    build   take every instance a run localized correctly and whose diagnosis flagged an
            assertion, and write the input the aspect judge received (the weakness that was
            introduced, and the flagged assertion with what the diagnosis found about it) to
            aspect_sheet.json, in shuffled order and without the judge's decision, which is
            held separately in aspect_key.json.

    score   read one label file per annotator ({item_id: match|no_match}), and report
            Fleiss' kappa among annotators and the agreement of the judge with their
            majority vote, overall and per unit kind, with Cohen's kappa.

Usage:
    python -m experiments.aspect_sheet build --eval outputs/experiments/main_final_aspects.json \
        --bench data/axebench.json
    python -m experiments.aspect_sheet score --labels a1.json a2.json a3.json a4.json a5.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

from experiments.aspects import diagnosed_assertion

SHEET = "outputs/experiments/aspect_sheet.json"
KEY = "outputs/experiments/aspect_key.json"
LABELS = ("match", "no_match")


def build(eval_path: str, bench_path: str, seed: int = 11) -> None:
    run = json.load(open(eval_path))
    aspect = {i["id"]: i["aspect"] for i in json.load(open(bench_path))["instances"]}
    items, key = [], {}
    for r in run["results"]:
        ae = r.get("aspect_eval")
        if not ae:
            continue
        flagged = diagnosed_assertion(r.get("diagnosis") or {}, r["unit"]) or ae["assertion"]
        item_id = f"q{len(items) + 1:03d}"
        items.append({"item_id": item_id, "weakness_introduced": aspect[r["id"]],
                      "flagged_assertion": flagged})
        key[item_id] = {"instance": r["id"], "unit_kind": r["unit_kind"],
                        "judge": "match" if ae.get("match") else "no_match"}
    random.Random(seed).shuffle(items)
    json.dump({"n": len(items), "labels": list(LABELS), "items": items},
              open(SHEET, "w"), indent=1)
    json.dump(key, open(KEY, "w"), indent=1)
    c = Counter(v["judge"] for v in key.values())
    print(f"{len(items)} items ({dict(c)}) -> {SHEET}; key -> {KEY}")


def _fleiss(rows: list) -> float:
    n = len(rows[0])
    cats = sorted({x for r in rows for x in r})
    p_j = {c: sum(r.count(c) for r in rows) / (len(rows) * n) for c in cats}
    p_i = [(sum(r.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows]
    pe = sum(v * v for v in p_j.values())
    return (sum(p_i) / len(p_i) - pe) / (1 - pe) if pe < 1 else 1.0


def _cohen(a: list, b: list) -> float:
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(label_paths: list) -> None:
    key = json.load(open(KEY))
    labels = [json.load(open(p)) for p in label_paths]
    ids = [i for i in key if all(i in l for l in labels)]
    rows = [[l[i] for l in labels] for i in ids]
    majority = {i: Counter(r).most_common(1)[0][0] for i, r in zip(ids, rows)}
    judge = [key[i]["judge"] for i in ids]
    human = [majority[i] for i in ids]
    agree = sum(j == h for j, h in zip(judge, human))
    print(f"items {len(ids)}, annotators {len(labels)}")
    if len(labels) > 1:
        print(f"Fleiss' kappa among annotators: {_fleiss(rows):.3f}")
    print(f"judge vs majority: {agree}/{len(ids)} = {100 * agree / len(ids):.1f}%, "
          f"Cohen's kappa {_cohen(judge, human):.3f}")
    by = defaultdict(list)
    for i in ids:
        by[key[i]["unit_kind"]].append(key[i]["judge"] == majority[i])
    for k, v in sorted(by.items()):
        print(f"  {k:<7} {sum(v)}/{len(v)}")
    print(f"aspect accuracy under the human majority: "
          f"{sum(h == 'match' for h in human)}/{len(ids)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--eval", required=True)
    b.add_argument("--bench", default="data/axebench.json")
    s = sub.add_parser("score")
    s.add_argument("--labels", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.eval, a.bench)
    else:
        score(a.labels)
