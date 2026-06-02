from typing import Optional

from langchain_openai import ChatOpenAI

from apex.models import ExamQuestion, ExecutionStep, Trajectory
from apex.llm import get_workflow_llm
from target_workflow.agents import run_planner, run_coder, run_verifier


def execute_workflow(exam: ExamQuestion, llm: Optional[ChatOpenAI] = None) -> Trajectory:
    if llm is None:
        llm = get_workflow_llm()

    steps: list[ExecutionStep] = []
    task = exam.task_description

    plan = run_planner(task, llm)
    steps.append(ExecutionStep(agent_id="planner", step_type="output", content=plan))

    code = run_coder(plan, llm)
    steps.append(ExecutionStep(agent_id="coder", step_type="output", content=code))

    verdict = run_verifier(task, code, llm)
    steps.append(ExecutionStep(agent_id="verifier", step_type="output", content=verdict))

    return Trajectory(exam_id=exam.id, steps=steps)
