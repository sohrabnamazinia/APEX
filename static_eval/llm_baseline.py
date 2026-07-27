import json
import uuid
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import ExamQuestion, WorkflowDefinition
from apex.nodes.node1_initialization import run_node1
from apex.nodes.node2_expansion import run_node2
from target_workflow.executor import execute_workflow

TASK_GEN_SYSTEM = """You are an expert exam designer for evaluating LLM-based agentic workflows.
Generate diverse coding tasks that, when executed by the workflow, produce trajectories
that reveal evidence about the workflow's evaluation assertions."""

TASK_GEN_PROMPT = """Generate exactly {k} diverse Python coding tasks to evaluate this workflow.

WORKFLOW:
{workflow_summary}

RUBRIC ASSERTIONS (all leaf nodes — use these to guide task design):
{assertions_text}

TASK DESIGN RULES:
1. Each task is a self-contained Python coding problem
2. Vary difficulty and problem type across tasks — no repeats
3. Include edge cases in each task description that stress-test different assertions
4. Some tasks should include subtle bugs or tricky requirements to expose verifier weaknesses
5. Cover different assertion areas across the set of tasks

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "tasks": [
    {{
      "id": "llm_task_{n}",
      "task_description": "Implement a Python ...",
      "expected_behavior": "The workflow should ..."
    }}
  ]
}}"""

JUDGE_SYSTEM = """You are an expert judge performing a one-shot evaluation of an LLM-based agentic workflow.

You receive several execution trajectories and a fixed evaluation rubric.
Assess each leaf assertion based on all available evidence across all trajectories.
Be rigorous: base scores strictly on observable trajectory content, not assumptions."""

JUDGE_PROMPT = """Evaluate the following rubric assertions for a coding workflow using all provided execution trajectories.

WORKFLOW:
{workflow_summary}

EXECUTION TRAJECTORIES (all tasks run in one batch):
{trajectories_text}

RUBRIC ASSERTIONS TO EVALUATE:
{assertions_text}

Score each assertion (0.0-1.0) based on aggregate evidence across ALL trajectories.
Identify which workflow component is most associated with each assertion.

SCORING SCALE:
  0.9-1.0  Strong evidence the assertion HOLDS
  0.6-0.8  Moderate evidence it holds
  0.4-0.6  Ambiguous / mixed evidence
  0.2-0.4  Moderate evidence it FAILS
  0.0-0.2  Strong evidence it fails

IMPORTANT — both extremes are informative:
- Clear support → score 0.9-1.0 confidently, do not hedge toward 0.5
- Clear contradiction → score 0.0-0.2 confidently, a low score is equally valuable
- Only use 0.4-0.6 when evidence is genuinely mixed or absent

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "evaluations": [
    {{
      "assertion_id": "node_id",
      "score": 0.0,
      "evidence": "observation from trajectories",
      "associated_components": ["agent_id"]
    }}
  ]
}}"""


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def run_llm_baseline(
    workflow: WorkflowDefinition,
    examiner_llm: ChatOpenAI,
    workflow_llm: ChatOpenAI,
    k: int = 4,
) -> dict:
    # Step 1: Build rubric
    print("\n=== LLM BASELINE: Building rubric ===")
    tree = run_node1(workflow, examiner_llm)

    # Step 2: Expand rubric (same as APEX node 2, budget not exhausted)
    print("=== LLM BASELINE: Expanding rubric nodes ===")
    tree, _ = run_node2(tree, workflow, budget_exhausted=False, llm=examiner_llm)
    leaves = tree.all_leaves()
    print(f"  Rubric has {len(leaves)} leaf assertions after expansion")

    # Step 3: LLM generates k tasks based on rubric
    print(f"=== LLM BASELINE: Generating {k} tasks via LLM ===")
    assertions_text = "\n".join(f"  [{n.id}] {n.assertion}" for n in leaves)
    prompt = TASK_GEN_PROMPT.format(
        k=k,
        workflow_summary=workflow.to_summary(),
        assertions_text=assertions_text,
        n="{n}",
    )
    response = examiner_llm.invoke(
        [SystemMessage(content=TASK_GEN_SYSTEM), HumanMessage(content=prompt)]
    )
    raw = _strip_fences(response.content)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"tasks": []}

    tasks: list[ExamQuestion] = [
        ExamQuestion(
            id=t.get("id") or f"llm_task_{uuid.uuid4().hex[:6]}",
            task_description=t["task_description"],
            target_assertion_ids=[],
            expected_behavior=t.get("expected_behavior", ""),
        )
        for t in data.get("tasks", [])
    ]
    print(f"  → {len(tasks)} tasks generated:")
    for t in tasks:
        print(f"     [{t.id}] {t.task_description[:90]}...")

    # Step 4: Run all tasks through workflow
    print("=== LLM BASELINE: Running tasks through workflow ===")
    collected: list[tuple[ExamQuestion, str]] = []
    for task in tasks:
        print(f"  Running {task.id}...")
        traj = execute_workflow(task, workflow, workflow_llm)
        collected.append((task, traj.to_text()))

    # Step 5: One-shot judge evaluation
    print("=== LLM BASELINE: One-shot judge evaluation ===")
    trajectories_text = ""
    for task, traj_text in collected:
        sep = "=" * 50
        trajectories_text += f"\n{sep}\nTASK [{task.id}]: {task.task_description[:100]}\n{sep}\n"
        trajectories_text += traj_text

    judge_prompt = JUDGE_PROMPT.format(
        workflow_summary=workflow.to_summary(),
        trajectories_text=trajectories_text,
        assertions_text=assertions_text,
    )
    response = examiner_llm.invoke(
        [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=judge_prompt)]
    )
    raw = _strip_fences(response.content)
    try:
        result_data = json.loads(raw)
    except json.JSONDecodeError:
        result_data = {"evaluations": []}

    for ev in result_data.get("evaluations", []):
        node = tree.get(ev.get("assertion_id", ""))
        if node:
            node.confidence = float(ev.get("score", 0.5))
            if ev.get("evidence"):
                node.evidence.append(ev["evidence"])
            for c in ev.get("associated_components", []):
                if c not in node.components:
                    node.components.append(c)

    tree.sync_internal_confidences()

    leaf_scores = {
        n.id: {
            "score": n.confidence,
            "assertion": n.assertion,
            "components": n.components,
        }
        for n in tree.all_leaves()
    }

    return {
        "rubric_tree": tree.to_dict(),
        "leaf_scores": leaf_scores,
        "evaluations": result_data.get("evaluations", []),
        "total_tasks_run": len(tasks),
        "tasks": [{"id": t.id, "task_description": t.task_description} for t in tasks],
        "method": "single_pass_llm_evaluation",
    }
