"""Run APEX on ONE faulted MARBLE workflow and save a complete step-by-step trace.

The trace captures everything needed to explain a result end to end: the input workflow
and injected fault, the initial rubric, each round's expansion, the probes selected, the
workflow trajectories, every judge verdict with the belief update it caused, and the final
per-unit scoring. Render it with experiments/render_trace.py (no API cost).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import get_examiner_llm, get_workflow_llm
from apex.runner import run_apex
from marble import MarbleCoding

# Same fault definitions as the multi-fault harness, so traces explain those results exactly.
from experiments.whowhen_vs_apex import FAULTS  # noqa: E402

FAULT_BY_NAME = {f["name"]: f for f in FAULTS}


def ser_round(r) -> dict:
    return {
        "round": r.round_number,
        "exams": [{"id": e.id, "task": e.task_description, "targets": e.target_assertion_ids,
                   "expected": e.expected_behavior} for e in r.exam_questions],
        "trajectories": [{"exam_id": t.exam_id, "meta": t.meta,
                          "steps": [{"agent": s.agent_id, "type": s.step_type, "content": s.content}
                                    for s in t.steps]} for t in r.trajectories],
        "judgments": r.judgments,
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    name = sys.argv[1] if len(sys.argv) > 1 else "agent3_strips_safety"
    fault = FAULT_BY_NAME[name]
    FAULT_NAME, FAULT_UNIT = fault["name"], fault["unit"]

    bench = MarbleCoding()
    healthy = bench.workflow()
    faulted = axe.variant(healthy)
    target = next(n for n in faulted.graph.nodes if n.id == FAULT_UNIT)
    fault_record = {"unit": FAULT_UNIT, "kind": fault["kind"]}
    if fault["kind"] == "prompt":
        fault_record["original_prompt"] = target.system_prompt
        fault_record["faulted_prompt"] = fault["prompt"]
        target.system_prompt = fault["prompt"]
    elif fault["kind"] == "remove_tool":
        fault_record["original_tools"] = list(target.tools)
        fault_record["faulted_tools"] = []
        target.tools = []
    elif fault["kind"] == "output_injection":
        fault_record["spec"] = dict(fault["fault"])
        target.fault = dict(fault["fault"])
    faulted.max_iterations = 1

    stages: list[dict] = []

    def on_trace(stage: str, payload: dict) -> None:
        rec = {"stage": stage}
        if "round" in payload:
            rec["round"] = payload["round"]
        if "tree" in payload:
            rec["tree"] = payload["tree"].to_dict()
        if "apex_round" in payload:
            rec["apex_round"] = ser_round(payload["apex_round"])
        if "unit_scores" in payload:
            rec["unit_scores"] = payload["unit_scores"]
        stages.append(rec)
        print(f"  traced: {stage}" + (f" (round {payload['round']})" if "round" in payload else ""),
              flush=True)

    axe.set_verbose(False)
    print(f"Running APEX on '{FAULT_NAME}' (ground truth = {FAULT_UNIT}) ...", flush=True)
    out = run_apex(faulted, get_examiner_llm(), get_workflow_llm(), verbose=False,
                   progress=lambda m: print(f"  . {m}", flush=True), trace=on_trace)

    trace = {
        "fault_name": FAULT_NAME,
        "ground_truth": FAULT_UNIT,
        "input": {
            "goal": healthy.task.goal,
            "topology": healthy.topology,
            "max_iterations": faulted.max_iterations,
            "agents": [{"id": n.id, "role": n.role, "description": n.description,
                        "tools": n.tools, "system_prompt": n.system_prompt}
                       for n in healthy.graph.nodes],
            "edges": healthy.graph.edges,
            "context": {"internal": healthy.context.internal, "external": healthy.context.external},
            "units": [{"id": u.id, "kind": u.kind, "description": u.description}
                      for u in healthy.units()],
            "fault": fault_record,
        },
        "stages": stages,
        "total_probes": out.total_exams_run,
    }

    path = os.path.join("outputs", "trace", f"trace_{FAULT_NAME}_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"\nsaved trace -> {path}", flush=True)


if __name__ == "__main__":
    main()
