"""Export AXEBench instances as failure logs in the Who&When format.

Post-hoc attribution methods published after Who&When read its log format: a question, a
list of messages (`history`), and the labels `mistake_agent` and `mistake_step`. This writes
one such file per instance so that those methods run on AXEBench with their own code.

Every recorded step of the perturbed trajectory becomes one message, in order, so a method
sees exactly what the Who&When baselines of this repository see. `name` is the id of the
agent whose turn the step belongs to. For a step that is an engine record and not the
agent's own output, the content starts with the record type in brackets.

`mistake_agent` holds the perturbed unit. It is an agent id only for agent instances; a
method that can name only agents is necessarily wrong on the others.

Usage:
    python -m experiments.export_whowhen --bench data/axebench.json --split main \\
        --out outputs/external/whowhen_main
"""
from __future__ import annotations

import argparse
import json
import os

SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                      "splits.json")


def to_whowhen(inst: dict) -> dict:
    roles = {a["id"]: a.get("role", a["id"]) for a in inst["workflow"].get("agents", [])}
    history, first_output = [], {}
    for n, s in enumerate(inst["perturbed_trajectory"]):
        own = s["step_type"] == "output"
        if own:
            first_output.setdefault(s["agent_id"], n)
        history.append({"name": s["agent_id"], "role": roles.get(s["agent_id"], s["agent_id"]),
                        "content": s["content"] if own else f"[{s['step_type']}] {s['content']}"})
    return {"is_correct": False, "question": inst["task"], "question_ID": inst["id"],
            "ground_truth": "", "history": history,
            "mistake_agent": inst["unit"], "mistake_step": str(first_output.get(inst["unit"], "")),
            "mistake_reason": inst.get("aspect", ""), "unit_kind": inst["unit_kind"],
            "agents": [{"id": a, "role": r} for a, r in roles.items()]}


def main(bench_path: str, split: str, out_dir: str) -> None:
    instances = json.load(open(bench_path))["instances"]
    if split:
        ids = set(json.load(open(SPLITS))[split])
        instances = [i for i in instances if i["id"] in ids]
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for n, inst in enumerate(sorted(instances, key=lambda i: i["id"]), 1):
        json.dump(to_whowhen(inst), open(os.path.join(out_dir, f"{n}.json"), "w"), indent=1)
        index.append({"file": f"{n}.json", "id": inst["id"], "unit": inst["unit"],
                      "unit_kind": inst["unit_kind"]})
    json.dump(index, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    print(f"{len(index)} logs -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.bench, a.split, a.out)
