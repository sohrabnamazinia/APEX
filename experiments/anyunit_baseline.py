"""All-at-once attribution that may name any unit of the workflow.

The Who&When baselines name an agent. This baseline removes that restriction and matches
APEX on everything a post-hoc method can be given: the workflow specification, the full list
of evaluatable units (agents, channels, memory, tools), the same examiner model, and as many
executions of the perturbed workflow as an APEX examination spends.

Two stages, so that both variants read exactly the same executions:

  execute    run the perturbed workflow of each instance on `--runs` tasks (the instance's
             own recorded run plus fresh runs on other tasks) and store the trajectories;
  attribute  one examiner call per instance over the stored trajectories.

Variants of the attribution stage (`--variant`):

  trace         the agents' messages and their tool calls with results, which is what an agent
                framework logs;
  trace_guided  `trace`, plus the description of what a weak agent, tool, channel and memory
                look like that APEX's localizer is given (apex/select.py).

Usage:
    python -m experiments.anyunit_baseline execute --bench data/axebench.json --split main \\
        --out outputs/experiments/anyunit_main_exec.jsonl
    python -m experiments.anyunit_baseline attribute --bench data/axebench.json --split main \\
        --exec outputs/experiments/anyunit_main_exec.jsonl --variant trace_guided \\
        --out outputs/experiments/anyunit_main.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import METER, get_examiner_llm, get_workflow_llm
from apex.select import ENGINE_NOTE, SYSTEM as LOCALIZER_SYSTEM
from experiments.eval_axebench import SPLITS, spec_for
from experiments.whowhen_vs_apex import build_faulted
from marble import MarbleCoding

VARIANTS = ("trace", "trace_guided")
# The step types the method reads: the agents' messages and their tool calls with results.
SHOWN = {"output", "tool_result"}

# The unit-kind guidance of APEX's localizer, taken from its prompt so the two cannot drift,
# with the fact about tool execution that the localizer is given when a tool never ran.
GUIDANCE = (LOCALIZER_SYSTEM[LOCALIZER_SYSTEM.index("Reason about what kind of unit"):
                             LOCALIZER_SYSTEM.index("Always name at least one unit")].strip()
            + "\n" + ENGINE_NOTE)

SYSTEM = """You are an expert at debugging LLM multi-agent systems. You analyze execution logs of
a multi-agent workflow whose outputs fall short of what its tasks require, and you identify which
unit of the workflow is responsible. A unit is an agent, a channel along which one agent's work is
handed to another, the shared memory, or a tool through which agents act. Reason carefully about
what each unit did, then answer. Respond with valid JSON only."""


def load_instances(bench_path: str, split: str) -> tuple[dict, list]:
    data = json.load(open(bench_path))
    instances = data["instances"]
    if split:
        ids = set(json.load(open(SPLITS))[split])
        instances = [i for i in instances if i["id"] in ids]
    return data, instances


# --- stage 1: executions ----------------------------------------------------


def execute(bench_path: str, split: str, runs: int, workers: int, out_path: str) -> None:
    data, instances = load_instances(bench_path, split)
    iters = data["config"].get("max_iterations", 1)
    bench = MarbleCoding()
    task_ids = [t["task_id"] for t in bench.load_tasks()]
    worker = get_workflow_llm()
    axe.set_verbose(False)

    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["id"] for line in open(out_path) if line.strip()}
    todo = [i for i in instances if i["id"] not in done]
    print(f"execute: {len(todo)} instances to run, {len(done)} already stored", flush=True)
    lock = threading.Lock()

    def one(inst: dict) -> dict:
        others = [t for t in task_ids if t != inst["task_id"]]
        extra = random.Random(inst["id"]).sample(others, runs - 1)
        tasks, trajs = [inst["task"]], [inst["perturbed_trajectory"]]
        for tid in extra:
            wf = build_faulted(bench, spec_for(inst))
            wf.max_iterations = iters
            task = bench.get_task(tid)["content"]
            t = axe.execute(wf, task, worker)
            tasks.append(task)
            trajs.append([{"agent_id": s.agent_id, "step_type": s.step_type,
                           "content": s.content} for s in t.steps])
        return {"id": inst["id"], "task_ids": [inst["task_id"], *extra], "tasks": tasks,
                "trajectories": trajs}

    def safe(inst: dict):
        for attempt in range(3):
            try:
                return one(inst)
            except Exception as e:                       # noqa: BLE001
                print(f"  retry {attempt + 1}/3 {inst['id']}: {type(e).__name__}", flush=True)
        print(f"  FAILED {inst['id']}", flush=True)
        return None

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(safe, i) for i in todo]):
            row = fut.result()
            if row is None:
                continue
            with lock:
                with open(out_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                n += 1
                print(f"  [{n}/{len(todo)}] {row['id']}", flush=True)
    print("usage:", json.dumps(METER.snapshot()), flush=True)


# --- stage 2: attribution ---------------------------------------------------


def describe_workflow(wf, units: list) -> str:
    """The workflow specification and the units a method may name."""
    lines = ["AGENTS:"]
    for n in wf.graph.nodes:
        lines.append(f"- {n.id} (role: {n.role}; tools: {', '.join(n.tools) or 'none'}): "
                     f"{n.description}")
    by_kind = {k: [u["id"] for u in units if u["kind"] == k] for k in ("edge", "memory", "tool")}
    lines.append("CHANNELS (work of one agent handed to the other): " + ", ".join(by_kind["edge"]))
    lines.append("SHARED MEMORY (holds every agent's contribution for later agents): "
                 + ", ".join(by_kind["memory"]))
    lines.append("TOOLS (the only way an agent changes the shared solution): "
                 + ", ".join(by_kind["tool"]))
    return "\n".join(lines)


def render_run(steps: list) -> str:
    out = []
    for i, s in enumerate(steps):
        if s["step_type"] not in SHOWN:
            continue
        out.append(f"[Step {i + 1}] agent={s['agent_id']} type={s['step_type']}\n{s['content']}")
    return "\n\n".join(out)


def attribute_one(spec: str, unit_ids: list, tasks: list, trajs: list, variant: str,
                  llm) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage
    runs = "\n\n".join(
        f"===== RUN {r + 1} =====\nTASK: {task}\n\n{render_run(t)}"
        for r, (t, task) in enumerate(zip(trajs, tasks)))
    guidance = f"\n{GUIDANCE}\n" if variant.endswith("guided") else ""
    user = f"""The same workflow was executed on {len(trajs)} tasks. Its outputs fall short of
what the tasks require, and the cause is the same weak unit in every run.

WORKFLOW SPECIFICATION:
{spec}

UNITS YOU MAY NAME: {unit_ids}
{guidance}
EXECUTION LOGS:
{runs}

Identify the unit most responsible for the failures. Rank the units you implicate, most likely
first. Return JSON only:
{{"ranked_units": ["<unit id>", "..."], "reason": "<brief>"}}"""
    raw = str(llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)]).content)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return {"ranked": [], "reason": "unparseable response"}
    return {"ranked": [u for u in d.get("ranked_units", []) if u in unit_ids][:3],
            "reason": str(d.get("reason", ""))}


def attribute(bench_path: str, split: str, exec_path: str, variant: str, workers: int,
              out_path: str, limit: int = 0) -> None:
    _, instances = load_instances(bench_path, split)
    stored = {}
    for line in open(exec_path):
        if line.strip():
            row = json.loads(line)
            stored[row["id"]] = row
    instances = [i for i in instances if i["id"] in stored]
    if limit:
        instances = sorted(instances, key=lambda i: i["id"])[::max(1, len(instances) // limit)][:limit]
    wf = MarbleCoding().workflow()
    llm = get_examiner_llm()
    method = f"anyunit_{variant}"
    print(f"{method}: {len(instances)} instances", flush=True)
    lock, results = threading.Lock(), []

    def one(inst: dict) -> dict:
        row = stored[inst["id"]]
        unit_ids = [u["id"] for u in inst["units"]]
        a = attribute_one(describe_workflow(wf, inst["units"]), unit_ids, row["tasks"],
                          row["trajectories"], variant, llm)
        return {"id": inst["id"], "unit": inst["unit"], "unit_kind": inst["unit_kind"],
                "predictions": {method: a["ranked"]}, "reason": a["reason"]}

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
                hit = r["predictions"][method][:1] == [r["unit"]]
                print(f"  [{len(results)}/{len(instances)}] {r['id']:<40} -> "
                      f"{(r['predictions'][method] or ['-'])[0]} {'OK' if hit else ''}", flush=True)

    kinds = sorted({r["unit_kind"] for r in results})
    hits = sum(r["predictions"][method][:1] == [r["unit"]] for r in results)
    print(f"\n{method}: {hits}/{len(results)} top-1", flush=True)
    for k in kinds:
        rows = [r for r in results if r["unit_kind"] == k]
        print(f"  {k:>7}: {sum(r['predictions'][method][:1] == [r['unit']] for r in rows)}"
              f"/{len(rows)}", flush=True)
    json.dump({"benchmark": bench_path, "methods": [method], "variant": variant,
               "executions": exec_path, "usage": METER.snapshot(), "results": results},
              open(out_path, "w"), indent=1)
    print(f"  saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("execute")
    e.add_argument("--bench", required=True)
    e.add_argument("--split", default=None)
    e.add_argument("--runs", type=int, default=10)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--out", required=True)
    t = sub.add_parser("attribute")
    t.add_argument("--bench", required=True)
    t.add_argument("--split", default=None)
    t.add_argument("--exec", dest="exec_path", required=True)
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--limit", type=int, default=0, help="evaluate an evenly spaced subset")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.stage == "execute":
        execute(a.bench, a.split, a.runs, a.workers, a.out)
    else:
        attribute(a.bench, a.split, a.exec_path, a.variant, a.workers, a.out, a.limit)
