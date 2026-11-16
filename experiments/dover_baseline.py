"""DoVer on AXEBench: intervention-driven attribution from each instance's failed run.

For every instance, DoVer (`baselines/dover.py`) reads the recorded perturbed trajectory,
proposes up to `--k` hypotheses, and tests each by replaying the perturbed workflow from the
hypothesised turn with an edited message. Its prediction is the agent of the validated
hypothesis with the largest recovery (else its first hypothesis). It names agents only, so on
tool, channel and memory instances it cannot be correct; those rows are kept so that every
method is reported over the same instances.

Each finished instance is appended to `<out>.partial.jsonl`, so an interrupted run resumes
where it stopped; the summary JSON is written once all instances are done.

Usage:
    python -m experiments.dover_baseline --bench data/axebench.json --split main \\
        --out outputs/experiments/dover_main.json
    APEX_WORKFLOW_PATH=data/humaneval/workflow.json APEX_TASKS_PATH=data/humaneval/tasks.jsonl \\
    APEX_FAULTS_PATH=data/humaneval/faults.json python -m experiments.dover_baseline \\
        --bench data/humaneval/axebench_humaneval.json --split humaneval \\
        --out outputs/experiments/dover_humaneval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from baselines.dover import diagnose, to_json
from experiments.eval_axebench import SPLITS, rehydrate, spec_for
from experiments.eval_repair import grade
from experiments.whowhen_vs_apex import build_faulted
from marble import MarbleCoding

METHOD = "dover"


def main(bench_path: str, split: str, k: int, replays: int, workers: int, out_path: str,
         limit: int = 0) -> None:
    data = json.load(open(bench_path))
    instances = data["instances"]
    if split:
        ids = set(json.load(open(SPLITS))[split])
        instances = [i for i in instances if i["id"] in ids]
    if limit:
        instances = sorted(instances, key=lambda i: i["id"])[::max(1, len(instances) // limit)][:limit]
    iters = data["config"].get("max_iterations", 1)
    bench = MarbleCoding()
    roles = {n.id: f"{n.role}: {n.description}\n{n.system_prompt}"
             for n in bench.workflow().graph.nodes}
    examiner, worker = get_examiner_llm(), get_workflow_llm()
    axe.set_verbose(False)

    partial = out_path.replace(".json", ".partial.jsonl")
    results = []
    if os.path.exists(partial):
        results = [json.loads(line) for line in open(partial) if line.strip()]
    done = {r["id"] for r in results}
    todo = [i for i in instances if i["id"] not in done]
    print(f"{METHOD}: {len(instances)} instances, {len(todo)} to run, k={k}, "
          f"replays={replays}", flush=True)
    lock = threading.Lock()

    def one(inst: dict) -> dict:
        spec = spec_for(inst)

        def make_workflow():
            wf = build_faulted(bench, spec)
            wf.max_iterations = iters
            return wf

        r = diagnose(rehydrate(inst["perturbed_trajectory"], inst["id"]), inst["task"],
                     make_workflow, roles, examiner, worker,
                     lambda task, code: grade(task, code, examiner), k=k, replays=replays)
        return {"id": inst["id"], "unit": inst["unit"], "unit_kind": inst["unit_kind"],
                "predictions": {METHOD: [r.agent] if r.agent else []}, "step": r.step,
                "base_score": r.base_score, "replay_faithful": r.faithful,
                "hypotheses": to_json(r)}

    def safe(inst: dict):
        for attempt in range(3):
            try:
                return one(inst)
            except Exception as e:                       # noqa: BLE001
                print(f"  retry {attempt + 1}/3 {inst['id']}: {type(e).__name__}", flush=True)
        print(f"  FAILED {inst['id']}", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(safe, i) for i in todo]):
            r = fut.result()
            if r is None:
                continue
            with lock:
                results.append(r)
                with open(partial, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                pred = (r["predictions"][METHOD] or ["-"])[0]
                n_valid = sum(h["validated"] for h in r["hypotheses"])
                print(f"  [{len(results)}/{len(instances)}] {r['id']:<40} -> {pred} "
                      f"{'OK' if pred == r['unit'] else ''} ({n_valid} validated)", flush=True)

    agent_rows = [r for r in results if r["unit_kind"] == "agent"]
    hits = sum(r["predictions"][METHOD][:1] == [r["unit"]] for r in agent_rows)
    print(f"\n{METHOD}: {hits}/{len(agent_rows)} on agent instances", flush=True)
    print(f"usage: {json.dumps(METER.snapshot())}", flush=True)
    if len(results) < len(instances):
        print(f"  {len(instances) - len(results)} instance(s) missing; rerun to resume", flush=True)
        return
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"benchmark": bench_path, "methods": [METHOD], "k": k, "replays": replays,
               "usage": METER.snapshot(), "results": results}, open(out_path, "w"), indent=1)
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--k", type=int, default=3, help="hypotheses tested per instance")
    ap.add_argument("--replays", type=int, default=1, help="replays per intervention")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="evaluate an evenly spaced subset")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.bench, a.split, a.k, a.replays, a.workers, a.out, a.limit)
