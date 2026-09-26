"""Evaluate localization methods on a saved AXEBench file.

Generation and evaluation are separate stages (see generate_axebench.py): this reads a
fixed benchmark file so that every method is scored on exactly the same instances, and
so that rerunning a method does not regenerate the data.

The two families of method need different things from an instance, which is why the
benchmark stores both:

  * the baselines are PASSIVE -- they read the perturbed trajectory that was recorded;
  * APEX is ACTIVE -- it is handed the perturbed workflow and chooses its own probes, so
    it re-executes. It never sees the recorded trajectory, and it never sees the healthy
    run: no healthy reference exists when examining a workflow in the wild.

Every method therefore works from the same information: one perturbed workflow, no
reference version.

Usage
-----
    python -m experiments.eval_axebench --bench outputs/axebench/v1.json
    python -m experiments.eval_axebench --bench ... --methods apex random
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from apex.localize import tool_users
from apex.models import ExecutionStep, Trajectory
from apex.nodes.node1_initialization import run_node1
from apex.runner import run_apex
from apex.select import judge_select, rule_select
from experiments.aspects import diagnosed_assertion, score_aspect, weakest_assertion
from baselines import whowhen
from experiments.whowhen_vs_apex import FAULT_BY_NAME, METHODS, at_difficulty, build_faulted
from marble import MarbleCoding

APEX_METHODS = ("apex", "apex_rule")
SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                      "splits.json")


def rehydrate(steps: list, exam_id: str = "bench") -> Trajectory:
    return Trajectory(exam_id=exam_id,
                      steps=[ExecutionStep(agent_id=s["agent_id"], step_type=s["step_type"],
                                           content=s["content"]) for s in steps])


def spec_for(inst: dict) -> dict:
    """The perturbation spec behind an instance, at the severity it was generated with."""
    name = inst["perturbation"]["name"] if isinstance(inst["perturbation"], dict) else inst["perturbation"]
    base = FAULT_BY_NAME[name.split("@")[0]]
    return base if inst["severity"] in ("n/a", None) else at_difficulty(base, inst["severity"])


class Progress:
    def __init__(self, total: int) -> None:
        self.done, self.total, self.lock = 0, total, threading.Lock()

    def bump(self, label: str) -> None:
        with self.lock:
            self.done += 1
            print(f"[{self.done:>3}/{self.total}] {label}", flush=True)


def main(bench_path: str, methods: Optional[list] = None, workers: int = 4,
         out_path: Optional[str] = None, split: Optional[str] = None) -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    data = json.load(open(bench_path))
    instances = data["instances"]
    if split:
        # A named subset of the benchmark, e.g. the instances behind the main results.
        ids = set(json.load(open(SPLITS))[split])
        instances = [i for i in instances if i["id"] in ids]
    methods = methods or ["apex", "apex_rule", *METHODS, "random"]
    print(f"AXEBench: {len(instances)} instances from {bench_path}", flush=True)
    print(f"methods: {methods}", flush=True)

    bench = MarbleCoding()
    examiner, worker = get_examiner_llm(), get_workflow_llm()
    axe.set_verbose(False)
    users = tool_users(bench.workflow())
    all_units = [u.id for u in bench.workflow().units()]

    # One rubric, built once and deep-copied per instance, so that every diagnosis is
    # scored against identical assertions.
    import pickle
    cache = os.environ.get("APEX_RUBRIC_CACHE")
    if cache and os.path.exists(cache):
        base_tree = pickle.load(open(cache, "rb"))
    else:
        base_tree = run_node1(bench.workflow(), examiner)
        if cache:
            pickle.dump(base_tree, open(cache, "wb"))
    print(f"shared rubric: {len(base_tree.all_leaves())} assertions", flush=True)

    need_apex = any(m in APEX_METHODS for m in methods)
    prog = Progress(len(instances) * (1 if need_apex else 0)
                    + len(instances) * len([m for m in methods if m in METHODS]))
    results: list = []
    lock = threading.Lock()

    def diagnose(inst: dict) -> dict:
        row = {"id": inst["id"], "unit": inst["unit"], "unit_kind": inst["unit_kind"],
               "severity": inst["severity"], "predictions": {}}

        if need_apex:
            wf = build_faulted(bench, spec_for(inst))
            wf.max_iterations = data["config"].get("max_iterations", 1)
            out = run_apex(wf, examiner, worker, verbose=False,
                           tree=copy.deepcopy(base_tree))
            if "apex" in methods:
                row["predictions"]["apex"] = judge_select(out.unit_scores, examiner)["ranked"]
            if "apex_rule" in methods:
                row["predictions"]["apex_rule"] = rule_select(out.unit_scores, users)["ranked"]
            row["unit_scores"] = {u: round(i["net"], 4) for u, i in out.unit_scores.items()}
            # Full diagnosis (assertions, verdict counts) for the repair experiment, and the
            # number of workflow executions APEX spent, for cost accounting.
            row["diagnosis"] = json.loads(json.dumps(out.unit_scores, default=str))
            row["n_probes"] = out.total_exams_run
            row["n_rounds"] = len(out.rounds)

            # Did APEX identify not just WHICH unit is weak but WHAT is weak about it?
            # Only meaningful when it named the right unit, so this is conditional on a
            # correct localization and reported over that subset.
            if inst.get("aspect") and row["predictions"].get("apex", [None])[:1] == [inst["unit"]]:
                assertion = weakest_assertion(out.unit_scores, inst["unit"])
                if assertion:
                    row["aspect_eval"] = {**score_aspect(inst["aspect"],
                                                         diagnosed_assertion(out.unit_scores,
                                                                             inst["unit"]),
                                                         examiner),
                                          "assertion": assertion}
            prog.bump(f"apex {inst['id']}")

        traj = rehydrate(inst["perturbed_trajectory"], inst["id"])
        task = bench.get_task(inst["task_id"])["content"]
        for m in [m for m in methods if m in METHODS]:
            a = whowhen.attribute(traj, task, examiner, m)
            row["predictions"][m] = [a.agent] if a.agent else []
            prog.bump(f"{m} {inst['id']}")

        if "random" in methods:
            import random as _r
            row["predictions"]["random"] = [_r.Random(inst["id"]).choice(all_units)]
        return row

    def diagnose_safe(inst: dict) -> Optional[dict]:
        # A transient API failure (timeout, rate limit) on one instance must not discard the
        # whole run: retry it, and if it still fails, record it as failed and move on.
        for attempt in range(3):
            try:
                return diagnose(inst)
            except Exception as e:                       # noqa: BLE001
                print(f"  retry {attempt + 1}/3 {inst['id']}: {type(e).__name__}", flush=True)
        print(f"  FAILED {inst['id']}", flush=True)
        return None

    partial = (out_path or "eval") + ".partial"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(diagnose_safe, i) for i in instances]):
            r = fut.result()
            if r is None:
                continue
            with lock:
                results.append(r)
                json.dump({"results": results}, open(partial, "w"))

    # ---- scoring: top-1 overall and per unit kind ----
    tally: dict = defaultdict(lambda: [0, 0])
    by_kind: dict = defaultdict(lambda: [0, 0])
    for r in results:
        for m, pred in r["predictions"].items():
            hit = bool(pred) and pred[0] == r["unit"]
            tally[m][1] += 1; tally[m][0] += int(hit)
            key = f"{m}/{r['unit_kind']}"
            by_kind[key][1] += 1; by_kind[key][0] += int(hit)

    kinds = sorted({r["unit_kind"] for r in results})
    print("\n" + "=" * 72)
    print("LOCALIZATION ACCURACY (top-1)")
    print(f"  {'method':>16} {'overall':>10} " + " ".join(f"{k:>10}" for k in kinds))
    for m in methods:
        c, n = tally[m]
        cells = []
        for k in kinds:
            ck, nk = by_kind[f"{m}/{k}"]
            cells.append(f"{ck}/{nk}" if nk else "-")
        print(f"  {m:>16} {f'{c}/{n}':>10} " + " ".join(f"{x:>10}" for x in cells))

    # ---- aspect identification, over the instances APEX localized correctly ----
    scored = [r["aspect_eval"] for r in results if "aspect_eval" in r]
    if scored:
        matched = sum(1 for a in scored if a["match"])
        mean_score = sum(a["score"] for a in scored) / len(scored)
        print(f"\nASPECT IDENTIFICATION (over the {len(scored)} instances APEX localized correctly)")
        print(f"  match rate : {matched}/{len(scored)} = {matched/len(scored):.2f}")
        print(f"  match score: {mean_score:.1f}/100 mean")
        by_kind_asp: dict = defaultdict(lambda: [0, 0, 0])
        for r in results:
            if "aspect_eval" in r:
                e = by_kind_asp[r["unit_kind"]]
                e[0] += int(r["aspect_eval"]["match"]); e[1] += 1
                e[2] += r["aspect_eval"]["score"]
        for k, (m, n, tot) in sorted(by_kind_asp.items()):
            print(f"    {k:>8}: {m}/{n} matched, mean score {tot/n:.0f}")

    usage = METER.snapshot()
    print("\nLLM usage:", json.dumps(usage))

    out_path = out_path or os.path.join(
        "outputs", "experiments", f"eval_{datetime.now():%Y%m%d_%H%M%S}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"benchmark": bench_path, "methods": methods,
                   "aspect_eval": {"n": len(scored),
                                   "matched": sum(1 for a in scored if a["match"]),
                                   "mean_score": (sum(a["score"] for a in scored) / len(scored))
                                                 if scored else None},
                   "tally": {k: v for k, v in tally.items()},
                   "by_kind": {k: v for k, v in by_kind.items()},
                   "usage": usage, "results": results}, fh, indent=1)
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default=None, help="evaluate only this split of data/splits.json")
    a = ap.parse_args()
    main(a.bench, methods=a.methods, workers=a.workers, out_path=a.out, split=a.split)
