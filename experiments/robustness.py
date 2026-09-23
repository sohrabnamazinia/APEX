"""Robustness of APEX across workflow topologies (appendix H).

The main table runs one topology: the MARBLE coding team as a mesh, where every agent acts
each round. This script regenerates the same faults, on the same tasks, for two other
topologies of the same three agents, so that the only thing differing between arms is how
the units are wired:

    mesh   every agent talks to every other (the main-table setting)
    chain  agent1 -> agent2 -> agent3, a single pass
    star   agent1 is the hub; the others reach each other only through it

The edge faults are filtered per topology, since an edge that does not exist in a topology
cannot be cut in it. Everything else (the agent, tool and memory faults, the tasks, the
probe budget, the selector) is identical.

Usage:
    python -m experiments.robustness --arm chain --tasks 42 20 --out outputs/axebench/rob_chain.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import get_workflow_llm
from experiments.aspects import aspect_for
from experiments.generate_axebench import Instance, _perturbation_dict, _serialize, _spec_dict
from experiments.whowhen_vs_apex import FAULTS, at_difficulty, build_faulted, ground_truth, manifested
from marble import MarbleCoding

ARMS = {
    "mesh": "marble/coding_workflow.json",
    "chain": "marble/coding_workflow_chain.json",
    "star": "marble/coding_workflow_star.json",
}

# Which edges each topology actually has, so an edge fault is only generated where the
# channel it cuts exists.
# Exactly two edge faults per arm, so the arms stay balanced: the mesh has a third channel
# (agent1<->agent3), but cutting it as well would give the mesh more edge instances than the
# other two and make the arms incomparable.
EDGES_PRESENT = {
    "mesh": {"edge_a1_a2_cut", "edge_a2_a3_cut"},
    "chain": {"edge_a1_a2_cut", "edge_a2_a3_cut"},
    "star": {"edge_a1_a2_cut", "edge_a1_a3_cut"},
}

# Two faults per unit kind, so every arm has the same 8 and no kind dominates.
KEEP = {"agent1_stub_output", "agent3_stub_output",
        "create_code_unavailable", "revise_code_unavailable",
        "memory_truncates", "memory_drops"}


def faults_for(arm: str) -> list:
    out = []
    for f in FAULTS:
        if f["name"] in KEEP or f["name"] in EDGES_PRESENT[arm]:
            out.append(at_difficulty(f, "severe") if f["kind"] in ("output_injection",) else f)
    return out


def generate(arm: str, task_ids: list, workers: int, out_path: str,
             max_iterations: int = 1) -> str:
    os.environ["APEX_WORKFLOW_PATH"] = os.path.abspath(ARMS[arm])
    bench = MarbleCoding(workflow_path=os.path.abspath(ARMS[arm]))
    worker = get_workflow_llm()
    axe.set_verbose(False)

    # Every arm runs one pass per agent, as the main table does. The mesh workflow file
    # carries max_iterations = 5, which would make its runs longer than the other arms'
    # and incomparable with the main results.
    wf = bench.workflow()
    wf.max_iterations = max_iterations
    topology = wf.topology
    clean_spec = _spec_dict(wf)
    all_units = [{"id": u.id, "kind": u.kind} for u in wf.units()]
    specs = faults_for(arm)
    print(f"[{arm}] topology={topology} units={[u['id'] for u in all_units]}", flush=True)
    print(f"[{arm}] {len(specs)} faults x {len(task_ids)} tasks", flush=True)

    healthy = {}

    def run_healthy(tid):
        w = axe.variant(bench.workflow())
        w.max_iterations = max_iterations
        try:
            return tid, axe.execute(w, bench.get_task(tid)["content"], worker,
                                    exam_id=f"healthy_{arm}_{tid}")
        except Exception as e:
            print(f"[{arm}] healthy t{tid} FAILED {type(e).__name__}", flush=True)
            return tid, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(run_healthy, t) for t in task_ids]):
            tid, tr = fut.result()
            if tr is not None:
                healthy[tid] = tr
    print(f"[{arm}] healthy runs: {sorted(healthy)}", flush=True)

    def run_perturbed(spec, tid):
        w = build_faulted(bench, spec)
        w.max_iterations = max_iterations
        try:
            t = axe.execute(w, bench.get_task(tid)["content"], worker,
                            exam_id=f"{arm}_{spec['name']}_{tid}")
        except Exception as e:
            return spec, tid, None, False, f"execution failed: {type(e).__name__}"
        ok, why = manifested(spec, [t])
        print(f"[{arm}] {spec['name']} t{tid} {'OK' if ok else 'did not manifest'}", flush=True)
        return spec, tid, t, ok, why

    instances = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_perturbed, s, t) for s in specs for t in task_ids if t in healthy]
        for fut in as_completed(futs):
            spec, tid, tr, ok, why = fut.result()
            if tr is None:
                continue
            pert = _perturbation_dict(spec)
            instances.append(Instance(
                id=f"{spec['name']}__t{tid}",
                workflow_name=f"marble_coding_{arm}",
                topology=topology,
                task_id=tid,
                task=bench.get_task(tid)["content"],
                workflow=clean_spec,
                unit=ground_truth(spec),
                unit_kind=spec.get("unit_kind", "agent"),
                units=all_units,
                perturbation=pert,
                aspect=(aspect_for(pert) or {}).get("aspect", ""),
                aspect_keywords=(aspect_for(pert) or {}).get("keywords", []),
                severity=spec.get("name", "").split("@")[-1] if "@" in spec.get("name", "") else "n/a",
                healthy_trajectory_ref=f"t{tid}",
                perturbed_trajectory=_serialize(tr),
                manifested=ok,
                manifest_note=why,
            ))

    kept = [i for i in instances if i.manifested]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({
        "name": f"AXEBench-robustness-{arm}",
        "description": f"Same faults and tasks as the main table, on the {arm} topology.",
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": {"arm": arm, "task_ids": task_ids, "max_iterations": wf.max_iterations,
                   "workflow_path": ARMS[arm]},
        "healthy_runs": {f"t{tid}": _serialize(tr) for tid, tr in healthy.items()},
        "n_generated": len(instances),
        "n_kept": len(kept),
        "n_dropped_not_manifested": len(instances) - len(kept),
        "instances": [asdict(i) for i in kept],
    }, open(out_path, "w"), indent=1)
    by_kind = {}
    for i in kept:
        by_kind[i.unit_kind] = by_kind.get(i.unit_kind, 0) + 1
    print(f"[{arm}] kept {len(kept)}/{len(instances)} by kind {by_kind} -> {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--tasks", nargs="+", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-iterations", type=int, default=1)
    a = ap.parse_args()
    generate(a.arm, a.tasks, a.workers, a.out, a.max_iterations)
