"""Target-workflow execution through AXE.

`execute_workflow` is APEX's `Exec(W, probe) -> tau` call: it hands the workflow definition W
and the probe to AXE, which runs whatever topology the spec describes and returns the
trajectory.
"""
from typing import Optional

from apex.llm import get_workflow_llm
from apex.models import ExamQuestion, Trajectory, WorkflowDefinition
from axe.engine import run_workflow


def execute_workflow(
    exam: ExamQuestion,
    workflow: WorkflowDefinition,
    llm: Optional[object] = None,
) -> Trajectory:
    if llm is None:
        llm = get_workflow_llm()
    # A workflow may bring its own tools (a search tool, a visualizer); fall back to the
    # built-in registry when it does not.
    return run_workflow(workflow, exam.task_description, llm, exam_id=exam.id,
                        tools=getattr(workflow, "tool_registry", None))
