"""Dump the assertion judge's verdicts, with the evidence a human needs to check them.

Judge validation compares the judge's verdicts against human labels on the
same material. The saved evaluation files keep only the aggregated beliefs, so this script
re-runs APEX on a few benchmark instances and records, for every judgment it makes:

    the assertion, the unit it belongs to, the probe that was executed, the trajectory the
    judge read, and the judge's own verdict and evidence.

The labelling sheet built from this (judge_sheet.py) hides the last field, so the human
labels the same trajectory the judge saw without seeing what the judge said.

With `--healthy N` the unperturbed workflow is examined N times instead, against the rubric in
`APEX_RUBRIC_CACHE`. The judgments that fail there are what APEX reports about a workflow nobody
perturbed, and a sheet built from them lets a human check whether those reports are right.

Usage:
    python -m experiments.judge_dump --bench data/axebench.json \
        --ids agent1_stub_output@severe__t38 ... --out outputs/experiments/judgments.json
    APEX_RUBRIC_CACHE=<rubric.pkl> python -m experiments.judge_dump --healthy 4 \
        --out outputs/experiments/judgments_healthy.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from apex.runner import run_apex
from experiments.eval_axebench import spec_for
from experiments.whowhen_vs_apex import build_faulted
from marble import MarbleCoding


def dump(bench_path: str, ids: list, workers: int, out_path: str, healthy: int = 0) -> str:
    bench = MarbleCoding()
    examiner, worker = get_examiner_llm(), get_workflow_llm()
    axe.set_verbose(False)
    if healthy:
        cache = os.environ.get("APEX_RUBRIC_CACHE")
        tree = pickle.load(open(cache, "rb")) if cache else None
        chosen = [{"id": f"healthy_{k}", "unit": None, "unit_kind": "healthy"}
                  for k in range(healthy)]
    else:
        data = json.load(open(bench_path))
        chosen = [i for i in data["instances"] if i["id"] in ids] if ids else data["instances"]
    print(f"judge dump: {len(chosen)} instances", flush=True)

    def one(inst: dict) -> dict:
        if healthy:
            out = run_apex(axe.variant(bench.workflow()), examiner, worker, verbose=False,
                           tree=copy.deepcopy(tree))
        else:
            wf = build_faulted(bench, spec_for(inst))
            wf.max_iterations = data["config"].get("max_iterations", 1)
            out = run_apex(wf, examiner, worker, verbose=False)
        traj = {}
        for rnd in out.rounds:
            for q, t in zip(rnd.exam_questions, rnd.trajectories):
                traj[q.id] = {"task": q.task_description,
                              "expected": q.expected_behavior,
                              "steps": [{"agent_id": s.agent_id, "step_type": s.step_type,
                                         "content": s.content} for s in t.steps]}
        rows = []
        for rnd in out.rounds:
            for j in rnd.judgments:
                rows.append({**j, "instance": inst["id"], "round": rnd.round_number,
                             "probe": traj.get(j["exam_id"], {})})
        print(f"  {inst['id']}: {len(rows)} judgments", flush=True)
        return {"instance": inst["id"], "true_unit": inst["unit"],
                "unit_kind": inst["unit_kind"], "judgments": rows}

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, i) for i in chosen]):
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"  instance failed: {type(e).__name__}: {e}", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"bench": bench_path, "usage": METER.snapshot(), "runs": results},
              open(out_path, "w"), indent=1)
    n = sum(len(r["judgments"]) for r in results)
    print(f"saved {n} judgments from {len(results)} runs -> {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--healthy", type=int, default=0,
                    help="examine the unperturbed workflow this many times instead")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dump(a.bench, a.ids or [], a.workers, a.out, a.healthy)
