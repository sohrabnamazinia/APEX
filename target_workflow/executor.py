"""Target-workflow execution — now delegated to AXE.

`execute_workflow` is APEX's `Exec(W, probe) → τ` call. It no longer hard-codes a
Planner→Coder→Verifier chain; it hands the workflow definition W and the probe to AXE,
which runs whatever graph/topology the spec describes and returns the trajectory.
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
    return run_workflow(workflow, exam.task_description, llm, exam_id=exam.id)
