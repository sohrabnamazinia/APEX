"""Compile a workflow from a natural-language description and save it as a workflow file.

The saved file has the same layout as marble/coding_workflow.json, so every experiment can run
it through APEX_WORKFLOW_PATH.

Usage:
    python -m experiments.compile_workflow --description data/humaneval/description.txt \
        --tools create_code revise_code --out data/humaneval/workflow.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import get_examiner_llm


def to_file(wf) -> dict:
    nodes = []
    for n in wf.graph.nodes:
        nodes.append({"id": n.id, "role": n.role, "description": n.description,
                      "system_prompt": n.system_prompt, "tools": list(n.tools)})
    edges = [{"from": e.get("from"), "to": e.get("to"), "relation": e.get("relation", "")}
             for e in wf.graph.edges]
    return {"graph": {"nodes": nodes, "edges": edges},
            "task": {"goal": wf.task.goal, "constraints": list(wf.task.constraints),
                     "success_criteria": list(wf.task.success_criteria)},
            "context": {"internal": dict(wf.context.internal or {}),
                        "external": dict(wf.context.external or {})},
            "topology": wf.topology, "max_iterations": wf.max_iterations}


def main(description_path: str, tools: list, out_path: str) -> None:
    compiled = axe.compile(open(description_path).read(), tools=tools, llm=get_examiner_llm())
    spec = to_file(compiled.definition)
    json.dump(spec, open(out_path, "w"), indent=2)
    print(f"units: {[u.id for u in compiled.definition.units()]}")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--description", required=True)
    ap.add_argument("--tools", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.description, a.tools, a.out)
