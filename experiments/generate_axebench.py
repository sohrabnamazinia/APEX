"""Generate AXEBench: the labeled unit-level weakness-localization benchmark.

A benchmark that is released as an artifact has to be built ONCE and then evaluated
against repeatedly. Fusing generation with evaluation, as the comparison harness did,
regenerates the data on every run: the numbers are then not strictly comparable across
runs, there is nothing fixed to release, and every rerun pays to execute the workflow
again even when only the diagnosis changed.

This stage therefore does only the generation half:

    for each (workflow, task, unit, severity):
        run the workflow clean          -> healthy trajectory
        perturb exactly one unit
        run it again on the same task   -> perturbed trajectory
        keep the instance only if the perturbation actually took effect
        label it with the perturbed unit

and writes the instances to a single JSON file. Diagnosis methods (APEX and the
baselines) read that file; they never execute a workflow themselves.

Usage
-----
    python -m experiments.generate_axebench --tasks 5 --out outputs/axebench/v1.json
    python -m experiments.generate_axebench --units agent tool edge --severities severe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import get_workflow_llm
from experiments.aspects import aspect_for
from experiments.whowhen_vs_apex import (
    DIFFICULTY,
    FAULTS,
    at_difficulty,
    build_faulted,
    ground_truth,
    manifested,
)
from marble import MarbleCoding


@dataclass
class Instance:
    """One labeled benchmark instance.

    Self-contained by design: `workflow` carries the full specification (agents with
    their prompts and tool permissions, the edges between them, the shared context) and
    `perturbation` carries the exact change that was applied, so the instance can be
    reconstructed and re-run without this repository. The healthy run is referenced by
    task id rather than copied, because it is shared by every perturbation of that task.
    """

    id: str
    workflow_name: str
    topology: str
    task_id: int
    task: str                                    # the task text given to the workflow
    workflow: dict = field(default_factory=dict)  # full spec, as executed (unperturbed)
    unit: str = ""                               # THE LABEL: the unit that was perturbed
    unit_kind: str = ""                          # agent | tool | edge | memory
    units: list = field(default_factory=list)    # the full answer space for this instance
    perturbation: dict = field(default_factory=dict)  # name, kind, target, parameters
    # What is weak about the unit, not merely which unit is weak. Known by construction
    # from the perturbation, exactly as the unit label is.
    aspect: str = ""
    aspect_keywords: list = field(default_factory=list)
    severity: str = "n/a"
    healthy_trajectory_ref: str = ""             # key into the file's `healthy_runs`
    perturbed_trajectory: list = field(default_factory=list)
    manifested: bool = False
    manifest_note: str = ""


def _serialize(traj) -> list:
    return [{"agent_id": s.agent_id, "step_type": s.step_type, "content": s.content}
            for s in traj.steps]


def _spec_dict(wf) -> dict:
    """The workflow as executed, in a form another implementation could run."""
    return {
        "topology": getattr(wf, "topology", "chain"),
        "max_iterations": getattr(wf, "max_iterations", 1),
        "agents": [{"id": n.id, "role": n.role, "description": n.description,
                    "system_prompt": n.system_prompt, "tools": list(n.tools)}
                   for n in wf.graph.nodes],
        "edges": [{"from": e.get("from"), "to": e.get("to"),
                   "relation": e.get("relation", "")} for e in wf.graph.edges],
        "task_spec": {"goal": wf.task.goal, "constraints": list(wf.task.constraints),
                      "success_criteria": list(wf.task.success_criteria)},
        "context": {"internal": dict(wf.context.internal or {}),
                    "external": dict(wf.context.external or {})},
    }


def _perturbation_dict(spec: dict) -> dict:
    """The exact change applied, including its parameters."""
    out = {"name": spec["name"], "kind": spec["kind"], "target": spec["unit"],
           "unit_kind": spec.get("unit_kind", "agent")}
    if "fault" in spec:
        out["parameters"] = dict(spec["fault"])
    if "blocked" in spec:
        out["blocked_from"] = list(spec["blocked"])
    return out


class Progress:
    def __init__(self, total: int) -> None:
        self.done, self.total, self.lock = 0, total, threading.Lock()

    def bump(self, label: str) -> None:
        with self.lock:
            self.done += 1
            print(f"[{self.done:>3}/{self.total}] {label}", flush=True)


def generate(
    n_tasks: int = 5,
    unit_kinds: Optional[list] = None,
    severities: Optional[list] = None,
    max_iterations: int = 1,
    workers: int = 6,
    task_seed: int = 7,
    out_path: Optional[str] = None,
    exclude_from: Optional[str] = None,
) -> str:
    bench = MarbleCoding()
    worker = get_workflow_llm()
    axe.set_verbose(False)

    wf = bench.workflow()
    wf.max_iterations = max_iterations
    topology = getattr(wf, "topology", "chain")
    clean_spec = _spec_dict(wf)
    all_units = [{"id": u.id, "kind": u.kind} for u in wf.units()]
    unit_kinds = unit_kinds or ["agent", "tool", "edge"]
    severities = severities or ["severe"]

    tasks = [t["task_id"] for t in bench.sample(n_tasks, seed=task_seed)]
    if exclude_from:
        # Extend an existing split: skip the tasks it already covers, so the instances that
        # have been evaluated stay exactly as they are.
        done = {i["task_id"] for i in json.load(open(exclude_from))["instances"]}
        tasks = [t for t in tasks if t not in done]

    # The instance grid. A severity level only applies to perturbations that have one
    # (output corruption); revoking a tool or severing a channel is all-or-nothing.
    plan: list = []
    for f in FAULTS:
        if f.get("unit_kind", "agent") not in unit_kinds:
            continue
        levels = severities if f["kind"] in ("output_injection", "memory_fault") else ["n/a"]
        for level in levels:
            spec = at_difficulty(f, level) if level != "n/a" else f
            for tid in tasks:
                plan.append((spec, level, tid))

    print(f"AXEBench generation: {len(plan)} candidate instances "
          f"({len(tasks)} tasks x {len({p[0]['name'] for p in plan})} perturbations)",
          flush=True)
    prog = Progress(len(plan) * 2)

    # The healthy run depends only on the task, so it is shared across every
    # perturbation of that task rather than repeated.
    healthy: dict = {}

    def run_healthy(tid: int):
        w = axe.variant(bench.workflow())
        w.max_iterations = max_iterations
        try:
            t = axe.execute(w, bench.get_task(tid)["content"], worker, exam_id=f"healthy_{tid}")
        except Exception as e:                      # one bad task must not sink the run
            prog.bump(f"healthy t{tid} FAILED: {type(e).__name__}")
            return tid, None
        prog.bump(f"healthy t{tid}")
        return tid, t

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(run_healthy, tid) for tid in tasks]):
            tid, t = fut.result()
            if t is not None:
                healthy[tid] = t
    plan = [(s_, lv, tid) for (s_, lv, tid) in plan if tid in healthy]
    if not plan:
        raise RuntimeError("no healthy run succeeded; aborting")

    def run_perturbed(spec, level, tid):
        w = build_faulted(bench, spec)
        w.max_iterations = max_iterations
        try:
            t = axe.execute(w, bench.get_task(tid)["content"], worker,
                            exam_id=f"{spec['name']}_{tid}")
        except Exception as e:
            prog.bump(f"{spec['name']} t{tid} FAILED: {type(e).__name__}")
            return spec, level, tid, None, False, f"execution failed: {type(e).__name__}"
        ok, why = manifested(spec, [t])
        prog.bump(f"{spec['name']} t{tid} {'OK' if ok else 'did not manifest'}")
        return spec, level, tid, t, ok, why

    out_path = out_path or os.path.join(
        "outputs", "axebench", f"axebench_{datetime.now():%Y%m%d_%H%M%S}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    instances: list = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_perturbed, s, lv, tid) for s, lv, tid in plan]
        for n_done, fut in enumerate(as_completed(futs), 1):
            spec, level, tid, t, ok, why = fut.result()
            if t is None:                            # execution failed; nothing to store
                continue
            instances.append(Instance(
                id=f"{spec['name']}__t{tid}",
                workflow_name="marble_coding",
                topology=topology,
                task_id=tid,
                task=bench.get_task(tid)["content"],
                workflow=clean_spec,
                unit=ground_truth(spec),
                unit_kind=spec.get("unit_kind", "agent"),
                units=all_units,
                perturbation=_perturbation_dict(spec),
                aspect=(aspect_for(_perturbation_dict(spec)) or {}).get("aspect", ""),
                aspect_keywords=(aspect_for(_perturbation_dict(spec)) or {}).get("keywords", []),
                severity=level,
                healthy_trajectory_ref=f"t{tid}",
                perturbed_trajectory=_serialize(t),
                manifested=ok,
                manifest_note=why,
            ))
            if n_done % 20 == 0:                     # periodic checkpoint
                with open(out_path + ".partial", "w") as fh:
                    json.dump({"instances": [asdict(i) for i in instances if i.manifested]},
                              fh)

    kept = [i for i in instances if i.manifested]
    dropped = len(instances) - len(kept)

    with open(out_path, "w") as fh:
        json.dump({
            "name": "AXEBench",
            "description": ("Labeled unit-level weakness-localization instances. Each instance "
                            "gives a complete agentic workflow, a task, the trajectory of a run "
                            "in which exactly one unit was perturbed, and that unit as the "
                            "label. `healthy_trajectory_ref` keys into `healthy_runs`, the "
                            "unperturbed run of the same task."),
            "generated": datetime.now().isoformat(timespec="seconds"),
            "config": {"n_tasks": n_tasks, "task_ids": tasks, "unit_kinds": unit_kinds,
                       "severities": severities, "max_iterations": max_iterations,
                       "task_seed": task_seed, "difficulty_levels": DIFFICULTY},
            "healthy_runs": {f"t{tid}": _serialize(tr) for tid, tr in healthy.items()},
            "n_generated": len(instances),
            "n_kept": len(kept),
            "n_dropped_not_manifested": dropped,
            "instances": [asdict(i) for i in kept],
        }, fh, indent=1)

    by_kind: dict = {}
    for i in kept:
        by_kind[i.unit_kind] = by_kind.get(i.unit_kind, 0) + 1
    print(f"\nAXEBench: {len(kept)} instances kept, {dropped} dropped "
          f"(perturbation did not manifest)", flush=True)
    print(f"  by unit kind: {by_kind}", flush=True)
    print(f"  saved -> {out_path}", flush=True)
    if os.path.exists(out_path + ".partial"):
        os.remove(out_path + ".partial")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=5, help="tasks per perturbation")
    ap.add_argument("--units", nargs="*", default=None, help="unit kinds to perturb")
    ap.add_argument("--severities", nargs="*", default=None, help="severity levels")
    ap.add_argument("--max-iterations", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--task-seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude-from", default=None,
                    help="skip the tasks already covered by this benchmark file")
    a = ap.parse_args()
    generate(n_tasks=a.tasks, unit_kinds=a.units, severities=a.severities,
             max_iterations=a.max_iterations, workers=a.workers,
             task_seed=a.task_seed, out_path=a.out, exclude_from=a.exclude_from)
