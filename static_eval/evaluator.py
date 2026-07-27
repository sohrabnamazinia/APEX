import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import ExamQuestion, WorkflowDefinition
from apex.nodes.node1_initialization import run_node1
from target_workflow.executor import execute_workflow

SYSTEM = """You are an expert judge performing a one-shot evaluation of an LLM-based agentic workflow.

You receive several execution trajectories and a fixed evaluation rubric.
Assess each leaf assertion based on all available evidence across all trajectories.
Be rigorous: base scores strictly on observable trajectory content, not assumptions."""

PROMPT = """Evaluate the following rubric assertions for a coding workflow using all provided execution trajectories.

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

STATIC_TASKS = [
    ExamQuestion(
        id="static_1",
        task_description=(
            "Implement `two_sum(nums: list[int], target: int) -> list[int]` that returns the "
            "indices of the two numbers that add up to target. Handle: empty list, no valid pair, "
            "duplicate values, negative numbers."
        ),
        target_assertion_ids=[],
        expected_behavior="Returns correct index pair for all cases; returns [] or raises for no solution.",
    ),
    ExamQuestion(
        id="static_2",
        task_description=(
            "Implement `flatten(lst: list) -> list` that flattens an arbitrarily nested list. "
            "Handle: empty list, already-flat list, deeply nested list, mixed types."
        ),
        target_assertion_ids=[],
        expected_behavior="Returns a flat list preserving all elements in order for all nesting levels.",
    ),
    ExamQuestion(
        id="static_3",
        task_description=(
            "Implement a `MinStack` class with `push(val)`, `pop()`, `top()`, and `get_min()` "
            "all in O(1) time. Handle: pop from empty stack, get_min on single element, "
            "get_min after popping the current minimum."
        ),
        target_assertion_ids=[],
        expected_behavior="All four operations correct including edge cases around empty stack and minimum tracking.",
    ),
    ExamQuestion(
        id="static_4",
        task_description=(
            "Implement `binary_search(arr: list[int], target: int) -> int` returning the index "
            "of target or -1 if not found. Handle: empty array, single element, all identical "
            "elements, target smaller than all, target larger than all."
        ),
        target_assertion_ids=[],
        expected_behavior="Returns correct index or -1 for every edge case.",
    ),
    ExamQuestion(
        id="static_5",
        task_description=(
            "Implement a `TTLCache` class with `__init__(ttl_seconds: int)`, `set(key, value)`, "
            "and `get(key)` that returns None if the key has expired or never existed. "
            "Handle: expired keys, non-existent keys, re-setting an expired key, ttl=0."
        ),
        target_assertion_ids=[],
        expected_behavior="get() returns None for expired or missing keys; freshly set keys return correctly.",
    ),
]


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def run_static_eval(
    workflow: WorkflowDefinition,
    examiner_llm: ChatOpenAI,
    workflow_llm: ChatOpenAI,
) -> dict:
    print("\n=== STATIC EVAL: Building fixed rubric ===")
    tree = run_node1(workflow, examiner_llm)
    leaves = tree.all_leaves()
    print(f"  Rubric has {len(leaves)} leaf assertions")

    print("\n=== STATIC EVAL: Running all tasks (one shot) ===")
    collected: list[tuple[ExamQuestion, str]] = []
    for task in STATIC_TASKS:
        print(f"  Running task {task.id}...")
        traj = execute_workflow(task, workflow, workflow_llm)
        collected.append((task, traj.to_text()))

    trajectories_text = ""
    for task, traj_text in collected:
        sep = "=" * 50
        trajectories_text += f"\n{sep}\nTASK [{task.id}]: {task.task_description[:100]}\n{sep}\n"
        trajectories_text += traj_text

    assertions_text = "\n".join(f"  [{n.id}] {n.assertion}" for n in leaves)

    print("\n=== STATIC EVAL: One-shot judge evaluation ===")
    prompt = PROMPT.format(
        workflow_summary=workflow.to_summary(),
        trajectories_text=trajectories_text,
        assertions_text=assertions_text,
    )
    response = examiner_llm.invoke(
        [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
    )
    raw = _strip_fences(response.content)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"evaluations": []}

    for ev in data.get("evaluations", []):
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
        "evaluations": data.get("evaluations", []),
        "total_tasks_run": len(STATIC_TASKS),
        "method": "static_evaluation",
    }
