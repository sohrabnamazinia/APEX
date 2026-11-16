"""Examine the unperturbed workflow with APEX.

Every instance of AXEBench contains a perturbation, so the benchmark alone cannot show what
APEX reports when nothing was perturbed. This runs `--n` independent examinations of the
healthy workflow against the same rubric as the perturbed runs (`APEX_RUBRIC_CACHE`) and
stores each diagnosis in the format of eval_axebench.py, with `unit` set to null.

The saved diagnoses feed experiments/abstain.py, which measures how well the failure
evidence separates healthy from perturbed workflows and whether the localizer declines to
name a unit when none is weak.

Usage:
    APEX_RUBRIC_CACHE=<rubric.pkl> python -m experiments.eval_healthy --n 40 \\
        --out outputs/experiments/healthy_main.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from apex.nodes.node1_initialization import run_node1
from apex.runner import run_apex
from apex.select import judge_select
from marble import MarbleCoding


def main(n: int, workers: int, out_path: str) -> None:
    bench = MarbleCoding()
    examiner, worker = get_examiner_llm(), get_workflow_llm()
    axe.set_verbose(False)
    cache = os.environ.get("APEX_RUBRIC_CACHE")
    if cache and os.path.exists(cache):
        base_tree = pickle.load(open(cache, "rb"))
    else:
        base_tree = run_node1(bench.workflow(), examiner)
        if cache:
            pickle.dump(base_tree, open(cache, "wb"))
    print(f"healthy: {n} examinations, rubric of {len(base_tree.all_leaves())} assertions",
          flush=True)

    results = []
    if os.path.exists(out_path + ".partial"):
        results = json.load(open(out_path + ".partial"))["results"]
    done = {r["id"] for r in results}
    lock = threading.Lock()

    def one(k: int) -> dict:
        wf = axe.variant(bench.workflow())
        out = run_apex(wf, examiner, worker, verbose=False, tree=copy.deepcopy(base_tree))
        return {"id": f"healthy_{k}", "unit": None, "unit_kind": "healthy",
                "predictions": {"apex": judge_select(out.unit_scores, examiner)["ranked"]},
                "unit_scores": {u: round(i["net"], 4) for u, i in out.unit_scores.items()},
                "diagnosis": json.loads(json.dumps(out.unit_scores, default=str)),
                "n_probes": out.total_exams_run, "n_rounds": len(out.rounds)}

    def safe(k: int):
        for attempt in range(3):
            try:
                return one(k)
            except Exception as e:                       # noqa: BLE001
                print(f"  retry {attempt + 1}/3 healthy_{k}: {type(e).__name__}", flush=True)
        return None

    todo = [k for k in range(n) if f"healthy_{k}" not in done]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(safe, k) for k in todo]):
            r = fut.result()
            if r is None:
                continue
            with lock:
                results.append(r)
                json.dump({"results": results}, open(out_path + ".partial", "w"))
                worst = min(i["failure"] for i in r["diagnosis"].values())
                print(f"  [{len(results)}/{n}] {r['id']}: strongest failure evidence "
                      f"{worst:+.3f}, forced choice {r['predictions']['apex'][:1]}", flush=True)

    json.dump({"methods": ["apex"], "workflow": os.environ.get("APEX_WORKFLOW_PATH", "default"),
               "rubric": cache, "usage": METER.snapshot(), "results": results},
              open(out_path, "w"), indent=1)
    print("usage:", json.dumps(METER.snapshot()))
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.n, a.workers, a.out)
