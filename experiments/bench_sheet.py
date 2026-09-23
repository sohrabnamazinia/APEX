"""Build a blind validity sheet for AXEBench instances, and score labels against the labels
the generator assigned (Appendix C, the number reported in Section 6.1).

An instance claims three things: that the perturbation fired in the recorded run, that the unit
named as weak is the one the perturbation broke, and that the aspect describes how it is weak.
The sheet shows the trajectory and the workflow's units, and withholds all three, so the check is
"does this trajectory show a weakness, and in which unit", not "do you agree with the label you
were just shown".

    build   sample N instances, stratified over unit kind, hiding unit, aspect, perturbation
            and manifest note.
    score   read labels (bench_labels.json: {id: {"manifested": bool, "unit": "<unit id>"}}) and
            report how often the generator's claim is confirmed.

Usage:
    python -m experiments.bench_sheet build --bench outputs/axebench/axebench_main160.json --n 40
    python -m experiments.bench_sheet score --labels outputs/experiments/bench_labels.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict

SHEET = "outputs/experiments/bench_sheet.json"
KEY = "outputs/experiments/bench_key.json"
STEP_CHARS = 6000


def build(bench_path: str, n: int, seed: int, sheet_path: str, key_path: str) -> None:
    data = json.load(open(bench_path))
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for i in data["instances"]:
        buckets[i["unit_kind"]].append(i)
    for b in buckets.values():
        rng.shuffle(b)
    per = max(1, n // max(1, len(buckets)))
    chosen = [i for k in sorted(buckets) for i in buckets[k][:per]][:n]
    rng.shuffle(chosen)

    # The instance id encodes the perturbation ("agent3_stub_output@severe__t12"), so the sheet
    # shows an opaque token instead; the mapping lives in the withheld key.
    items, key = [], {}
    for n_, i in enumerate(chosen):
        tok = f"inst_{n_:02d}"
        key[tok] = {"id": i["id"], "unit": i["unit"], "unit_kind": i["unit_kind"],
                    "aspect": i["aspect"], "perturbation": i["perturbation"],
                    "manifest_note": i["manifest_note"]}
        items.append({
            "id": tok,
            "task": i["task"][:1500],
            "units": [u["id"] for u in i["units"]],
            "trajectory": [{"unit": s["agent_id"], "type": s["step_type"],
                            "content": (s["content"] or "")[:STEP_CHARS]}
                           for s in i["perturbed_trajectory"]],
        })
    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    json.dump({"n": len(items), "bench": bench_path, "instruction":
               "For each instance: does the trajectory show a real weakness (manifested), and "
               "which unit of `units` is the weak one? Answer from the trajectory alone.",
               "items": items}, open(sheet_path, "w"), indent=1)
    json.dump(key, open(key_path, "w"), indent=1)
    print(f"{len(items)} instances -> {sheet_path} (labels withheld in {key_path})")
    print("composition:", Counter(key[i["id"]]["unit_kind"] for i in items))


def score(labels_path: str, key_path: str) -> None:
    labels = json.load(open(labels_path))
    key = json.load(open(key_path))
    common = [i for i in labels if i in key]
    man = [i for i in common if labels[i].get("manifested", True)]
    unit_ok = [i for i in man if labels[i].get("unit") == key[i]["unit"]]
    by_kind = defaultdict(lambda: [0, 0])
    for i in man:
        k = key[i]["unit_kind"]
        by_kind[k][1] += 1
        by_kind[k][0] += labels[i].get("unit") == key[i]["unit"]

    print(f"AXEBench validity on n = {len(common)} instances")
    print(f"  weakness visible in the trajectory: {len(man)}/{len(common)} = {len(man)/len(common)*100:.1f}%")
    print(f"  labelled unit confirmed:            {len(unit_ok)}/{len(man)} = {len(unit_ok)/len(man)*100:.1f}%")
    for k, (a, t) in sorted(by_kind.items()):
        print(f"    {k:>7}: {a}/{t} = {a/t*100:5.1f}%")
    dis = [i for i in man if labels[i].get("unit") != key[i]["unit"]]
    for i in dis:
        print(f"    disagreement {i}: label={key[i]['unit']} human={labels[i].get('unit')}")
    json.dump({"n": len(common), "manifested": len(man), "unit_confirmed": len(unit_ok),
               "by_kind": {k: {"confirmed": a, "n": t} for k, (a, t) in by_kind.items()},
               "disagreements": dis},
              open("outputs/experiments/bench_validity.json", "w"), indent=1)
    print("saved -> outputs/experiments/bench_validity.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bench", required=True)
    b.add_argument("--n", type=int, default=40)
    b.add_argument("--seed", type=int, default=5)
    b.add_argument("--sheet", default=SHEET)
    b.add_argument("--key", default=KEY)
    s = sub.add_parser("score")
    s.add_argument("--labels", required=True)
    s.add_argument("--key", default=KEY)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.bench, a.n, a.seed, a.sheet, a.key)
    else:
        score(a.labels, a.key)
