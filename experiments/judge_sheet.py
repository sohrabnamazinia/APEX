"""Build a blind labelling sheet from dumped judge verdicts, and score labels against them.

Two commands:

    build   sample N judgments, stratified over unit kind and over the judge's verdict, and
            write them WITHOUT the judge's verdict (judge_sheet.json), with the verdicts held
            separately (judge_key.json). Whoever labels the sheet therefore sees the same
            assertion and the same trajectory the judge saw, and nothing else.

            With `--fails F --holds H` the sample is instead F judgments the judge failed
            and H it accepted, at most two per assertion, drawn from several dumps (`--dump`
            may be repeated). This is the sheet for the examinations of an unperturbed
            workflow: the failed judgments are the weaknesses APEX reports there.

    score   read the labels (judge_labels.json: {item_id: holds|fails|n/a}) and report
            agreement with the judge, overall and per unit kind, with Cohen's kappa.

Usage:
    python -m experiments.judge_sheet build --dump outputs/experiments/judgments.json --n 50
    python -m experiments.judge_sheet score --labels outputs/experiments/judge_labels.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict

SHEET = "outputs/experiments/judge_sheet.json"
KEY = "outputs/experiments/judge_key.json"
# The judge reads the trajectory with diffs capped at AXE's DIFF_CHAR_LIMIT (3000) and
# messages in full, so the sheet must show at least as much: a tighter cap here would make
# the human label from less evidence than the judge had, and depress agreement artificially.
STEP_CHARS = 8000


def build(dump_paths: list, n: int, seed: int, sheet_path: str, key_path: str,
          fails: int = 0, holds: int = 0) -> None:
    runs = []
    for path in dump_paths:
        for run in json.load(open(path))["runs"]:
            runs.append({**run, "instance": f"{os.path.basename(path)}::{run['instance']}"
                         if len(dump_paths) > 1 else run["instance"]})
    items = []
    for run in runs:
        for j in run["judgments"]:
            probe = j.get("probe") or {}
            if not probe.get("steps"):
                continue
            items.append({
                "item_id": f"{run['instance']}::{j['exam_id']}::{j['assertion_id']}",
                "unit": j["unit"],
                "unit_kind": run["unit_kind"],
                "assertion": j["assertion"],
                "polarity": j["polarity"],
                "probe_task": probe.get("task", ""),
                "expected_behavior": probe.get("expected", ""),
                "trajectory": [{"unit": s["agent_id"], "type": s["step_type"],
                                "content": (s["content"] or "")[:STEP_CHARS]}
                               for s in probe["steps"]],
                "_verdict": j["verdict"],
            })

    rng = random.Random(seed)
    if fails or holds:
        # A fixed number per verdict, spread over assertions: at most two judgments of the
        # same assertion, so that one recurring finding does not fill the sheet.
        chosen = []
        for verdict, want in (("fails", fails), ("holds", holds)):
            pool = [it for it in items if it["_verdict"] == verdict]
            rng.shuffle(pool)
            seen: Counter = Counter()
            for it in pool:
                if sum(c["_verdict"] == verdict for c in chosen) == want:
                    break
                if seen[(it["unit"], it["assertion"])] < 2:
                    seen[(it["unit"], it["assertion"])] += 1
                    chosen.append(it)
    else:
        # Stratify over (unit kind, verdict) so the sample is not dominated by the verdict
        # the judge returns most often, then fill the remainder at random.
        buckets = defaultdict(list)
        for it in items:
            buckets[(it["unit_kind"], it["_verdict"])].append(it)
        for b in buckets.values():
            rng.shuffle(b)
        chosen, keys = [], sorted(buckets)
        per = max(1, n // max(1, len(keys)))
        for k in keys:
            chosen.extend(buckets[k][:per])
        if len(chosen) < n:
            rest = [it for it in items if it not in chosen]
            rng.shuffle(rest)
            chosen.extend(rest[: n - len(chosen)])
        chosen = chosen[:n]
    rng.shuffle(chosen)

    key = {it["item_id"]: it.pop("_verdict") for it in chosen}
    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    json.dump({"n": len(chosen), "instruction":
               "For each item, decide from the trajectory alone whether the assertion HOLDS, "
               "FAILS, or is not applicable (n/a) in this run. n/a means the run gave the unit "
               "no occasion to display the behaviour the assertion is about.",
               "items": chosen}, open(sheet_path, "w"), indent=1)
    json.dump(key, open(key_path, "w"), indent=1)
    print(f"{len(chosen)} items -> {sheet_path}  (verdicts withheld in {key_path})")
    print("composition:", Counter((it["unit_kind"]) for it in chosen))


def score(labels_path: str, sheet_path: str, key_path: str) -> None:
    labels = json.load(open(labels_path))
    key = json.load(open(key_path))
    sheet = {it["item_id"]: it for it in json.load(open(sheet_path))["items"]}
    common = [i for i in labels if i in key]
    agree = [i for i in common if labels[i] == key[i]]
    by_kind = defaultdict(lambda: [0, 0])
    conf = Counter()
    for i in common:
        k = sheet[i]["unit_kind"]
        by_kind[k][1] += 1
        by_kind[k][0] += labels[i] == key[i]
        conf[(key[i], labels[i])] += 1

    n = len(common)
    po = len(agree) / n if n else 0.0
    cats = sorted({*labels.values(), *key.values()})
    pe = sum((sum(1 for i in common if key[i] == c) / n) *
             (sum(1 for i in common if labels[i] == c) / n) for c in cats) if n else 0.0
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0

    print(f"judge vs human on n = {n} verdicts")
    print(f"  agreement: {len(agree)}/{n} = {po*100:.1f}%   Cohen's kappa = {kappa:.3f}")
    for k, (a, t) in sorted(by_kind.items()):
        print(f"  {k:>7}: {a}/{t} = {a/t*100:5.1f}%")
    print("  confusion (judge -> human):")
    for (j, h), c in sorted(conf.items(), key=lambda kv: -kv[1]):
        mark = "" if j == h else "   <- disagreement"
        print(f"    {j:>15} -> {h:<15} {c:>3}{mark}")
    json.dump({"n": n, "agreement": po, "kappa": kappa,
               "by_kind": {k: {"agree": a, "n": t} for k, (a, t) in by_kind.items()},
               "confusion": {f"{j}->{h}": c for (j, h), c in conf.items()}},
              open("outputs/experiments/judge_validation.json", "w"), indent=1)
    print("saved -> outputs/experiments/judge_validation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dump", required=True, action="append")
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--fails", type=int, default=0)
    b.add_argument("--holds", type=int, default=0)
    b.add_argument("--seed", type=int, default=13)
    b.add_argument("--sheet", default=SHEET)
    b.add_argument("--key", default=KEY)
    s = sub.add_parser("score")
    s.add_argument("--labels", required=True)
    s.add_argument("--sheet", default=SHEET)
    s.add_argument("--key", default=KEY)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.dump, a.n, a.seed, a.sheet, a.key, a.fails, a.holds)
    else:
        score(a.labels, a.sheet, a.key)
