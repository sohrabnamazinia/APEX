"""All-at-once attribution over several executions of the perturbed workflow.

An APEX examination executes the workflow about ten times, while a post-hoc method reads one
recorded trajectory. This baseline closes that gap: for every instance it executes the
perturbed workflow on `--runs` tasks (the instance's own recorded run plus fresh runs on other
tasks) and gives all the logs to all-at-once at once.

Usage:
    python -m experiments.multirun_baseline --bench data/axebench.json --split main \\
        --runs 10 --out outputs/experiments/main_aao10.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from baselines.whowhen import all_at_once_multi
from experiments.eval_axebench import SPLITS, rehydrate, spec_for
from experiments.whowhen_vs_apex import build_faulted
from marble import MarbleCoding

METHOD = "all_at_once_multi"


def main(bench_path: str, split: str, runs: int, workers: int, out_path: str) -> None:
    data = json.load(open(bench_path))
    instances = data["instances"]
    if split:
        ids = set(json.load(open(SPLITS))[split])
        instances = [i for i in instances if i["id"] in ids]
    iters = data["config"].get("max_iterations", 1)
    bench = MarbleCoding()
    task_ids = [t["task_id"] for t in bench.load_tasks()]
    worker, examiner = get_workflow_llm(), get_examiner_llm()
    axe.set_verbose(False)
    print(f"{METHOD}: {len(instances)} instances, {runs} runs each", flush=True)

    lock, results = threading.Lock(), []

    def one(inst: dict) -> dict:
        others = [t for t in task_ids if t != inst["task_id"]]
        extra = random.Random(inst["id"]).sample(others, runs - 1)
        trajs = [rehydrate(inst["perturbed_trajectory"], inst["id"])]
        tasks = [inst["task"]]
        for tid in extra:
            wf = build_faulted(bench, spec_for(inst))
            wf.max_iterations = iters
            task = bench.get_task(tid)["content"]
            trajs.append(axe.execute(wf, task, worker))
            tasks.append(task)
        a = all_at_once_multi(trajs, tasks, examiner)
        return {"id": inst["id"], "unit": inst["unit"], "unit_kind": inst["unit_kind"],
                "predictions": {METHOD: [a.agent] if a.agent else []}, "reason": a.reason}

    def safe(inst: dict):
        for attempt in range(3):
            try:
                return one(inst)
            except Exception as e:                       # noqa: BLE001
                print(f"  retry {attempt + 1}/3 {inst['id']}: {type(e).__name__}", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(safe, i) for i in instances]):
            r = fut.result()
            if r is None:
                continue
            with lock:
                results.append(r)
                json.dump({"results": results}, open(out_path + ".partial", "w"))
                hit = r["predictions"][METHOD][:1] == [r["unit"]]
                print(f"  [{len(results)}/{len(instances)}] {r['id']:<40} -> "
                      f"{(r['predictions'][METHOD] or ['-'])[0]} {'OK' if hit else ''}", flush=True)

    hits = sum(r["predictions"][METHOD][:1] == [r["unit"]] for r in results)
    print(f"\n{METHOD}: {hits}/{len(results)} top-1", flush=True)
    json.dump({"benchmark": bench_path, "methods": [METHOD], "runs": runs,
               "usage": METER.snapshot(), "results": results}, open(out_path, "w"), indent=1)
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.bench, a.split, a.runs, a.workers, a.out)
