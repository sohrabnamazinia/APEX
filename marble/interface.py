"""MARBLE coding benchmark interface.

Provides access to the MARBLE coding *data* (the 100 SRDD-derived task specs and the
3-agent developer team), and runs it through **AXE** -- not MARBLE's own runtime. The team
is a single workflow `W`; the 100 tasks are `task_input`s fed to it.

Two ways it's used:
  1. Directly -- `MarbleCoding().run(task_id)` executes the team on one task via AXE.
  2. Through APEX -- `MarbleCoding().workflow()` hands the same `W` to APEX, which runs it
     itself (APEX -> node4 -> AXE) for adaptive, iterative evaluation.
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Optional

from apex.models import (
    AgentNode,
    ExecutionContext,
    TaskSpec,
    WorkflowDefinition,
    WorkflowGraph,
)
from axe.engine import execute

_HERE = os.path.dirname(os.path.abspath(__file__))
# The workflow and task files can be overridden (APEX_WORKFLOW_PATH, APEX_TASKS_PATH) so the
# same pipeline runs other workflows and task sets without touching the defaults.
DEFAULT_WORKFLOW = os.environ.get(
    "APEX_WORKFLOW_PATH", os.path.join(_HERE, "coding_workflow.json"))
DEFAULT_TASKS = os.environ.get("APEX_TASKS_PATH", os.path.join(_HERE, "coding_tasks.jsonl"))


def _load_workflow(path: str) -> WorkflowDefinition:
    with open(path) as f:
        data = json.load(f)
    nodes = [AgentNode(**n) for n in data["graph"]["nodes"]]
    graph = WorkflowGraph(nodes=nodes, edges=data["graph"]["edges"])
    return WorkflowDefinition(
        graph=graph,
        task=TaskSpec(**data["task"]),
        context=ExecutionContext(**data["context"]),
        topology=data.get("topology", "chain"),
        max_iterations=data.get("max_iterations", 1),
    )


class MarbleCoding:
    """Task database + workflow accessor + AXE runner for the MARBLE coding benchmark."""

    def __init__(self, workflow_path: str = DEFAULT_WORKFLOW, tasks_path: str = DEFAULT_TASKS):
        self.workflow_path = workflow_path
        self.tasks_path = tasks_path
        self._tasks: Optional[list[dict]] = None

    # ----- task database -----------------------------------------------------
    def load_tasks(self) -> list[dict]:
        if self._tasks is None:
            with open(self.tasks_path) as f:
                self._tasks = [json.loads(line) for line in f if line.strip()]
        return self._tasks

    def get_task(self, task_id: int) -> dict:
        for t in self.load_tasks():
            if t["task_id"] == task_id:
                return t
        raise KeyError(f"no task with task_id={task_id}")

    def sample(self, n: int, seed: int = 0) -> list[dict]:
        tasks = self.load_tasks()
        return random.Random(seed).sample(tasks, min(n, len(tasks)))

    def __len__(self) -> int:
        return len(self.load_tasks())

    # ----- workflow ----------------------------------------------------------
    def workflow(self) -> WorkflowDefinition:
        """Return the 3-agent coding team as a WorkflowDefinition (for AXE or APEX)."""
        return _load_workflow(self.workflow_path)

    # ----- run via AXE -------------------------------------------------------
    def run(self, task_id: int, llm: Any = None, max_iterations: Optional[int] = None):
        """Execute the coding team on one task via AXE; returns the trajectory τ."""
        wf = self.workflow()
        if max_iterations is not None:
            wf.max_iterations = max_iterations
        task = self.get_task(task_id)
        if llm is None:
            from apex.llm import get_workflow_llm
            llm = get_workflow_llm()
        return execute(wf, task["content"], llm, exam_id=f"marble_coding_{task_id}")

    def run_many(
        self,
        task_ids: Optional[list[int]] = None,
        n: Optional[int] = None,
        llm: Any = None,
        max_iterations: Optional[int] = None,
    ) -> dict:
        if task_ids is None:
            chosen = self.sample(n) if n else self.load_tasks()
            task_ids = [t["task_id"] for t in chosen]
        if llm is None:
            from apex.llm import get_workflow_llm
            llm = get_workflow_llm()
        return {tid: self.run(tid, llm, max_iterations) for tid in task_ids}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="MARBLE coding benchmark interface (runs via AXE).")
    parser.add_argument("--list", action="store_true", help="list all task ids and names")
    parser.add_argument("--run", type=int, metavar="TASK_ID", help="run one task through the coding team")
    parser.add_argument("--sample", type=int, metavar="N", help="run N randomly sampled tasks")
    parser.add_argument("--max-iterations", type=int, default=None, help="override workflow max_iterations")
    args = parser.parse_args()

    bench = MarbleCoding()

    if args.list:
        for t in bench.load_tasks():
            print(f"  {t['task_id']:>3}  {t['name']}")
        print(f"\n{len(bench)} tasks.")
        return

    if args.run is not None:
        traj = bench.run(args.run, max_iterations=args.max_iterations)
        print(f"\n{len(traj.steps)} trajectory steps for task {args.run}.")
        return

    if args.sample is not None:
        results = bench.run_many(n=args.sample, max_iterations=args.max_iterations)
        print(f"\nran {len(results)} tasks: {list(results)}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
