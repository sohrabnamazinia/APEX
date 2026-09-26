import json
import os
import random
import uuid
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import ExamQuestion, RubricTree, WorkflowDefinition
from apex.tools.ranking import mmr_select, rank_by_uncertainty

SYSTEM = """You are an expert exam designer for evaluating LLM-based agentic workflows.

You design targeted task instances that, when executed by the workflow under examination,
produce execution traces that reveal evidence for evaluation assertions.

Crucially, every task you generate must be a CONCRETE INSTANCE of the workflow's own task
specification (T) — the same kind and domain of task the workflow is built to handle. You
probe the workflow within its intended task family; you never invent tasks outside it.

Each task is built around a primary assertion but naturally surfaces evidence for others too.
You must list assertions in DESCENDING RELEVANCE ORDER — the first assertion is the one
this task most directly probes, the last is the weakest connection."""

PROMPT = """Generate a pool of {pool_size} DIVERSE candidate exam task(s) for the workflow below.

WORKFLOW (note its TASK specification — every task you generate must be an instance of it):
{workflow_summary}

PRIMARY ASSERTIONS — each task must be built around one of these (most uncertain first):
{primary_assertions}

ALL UNRESOLVED ASSERTIONS — after designing each task, list ALL assertions it could
plausibly provide evidence for, in descending order of relevance to that task:
{all_assertions}

PREVIOUSLY ASKED TASKS — do NOT repeat or closely paraphrase any of these:
{previous_tasks}

EXAM DESIGN RULES:
1. Each task MUST be a concrete instance of the workflow's TASK specification above — same
   domain, format, and type of job the workflow is designed for. Do not drift outside it.
2. Distribute tasks across different primary assertions — maximise diversity and never
   reuse a task type already covered in previous rounds.
3. Design each task to stress-test its primary assertion — make it demand exactly the
   behavior the assertion is about, so a weak component reveals itself in the trace.
4. target_assertion_ids: list ALL assertions this task could provide ANY signal about —
   even indirectly. Primary first, then everything else in descending relevance. Order
   matters — it is used for scoring. When in doubt, include it.
5. Be generous with secondary targets — coordination, hand-offs, and agent-specific
   assertions are almost always partially evidenced by any task. Default to including.
6. Write expected_behavior precisely — the judge uses this to score all targets.

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "exam_questions": [
    {{
      "id": "eq_r{round}_{n}",
      "task_description": "A concrete task instance within the workflow's task family ...",
      "target_assertion_ids": ["primary_id", "secondary_id_1", "secondary_id_2"],
      "expected_behavior": "The workflow should correctly ..."
    }}
  ]
}}"""

TOP_K = 2       # questions selected per round after MMR
POOL_SIZE = 4   # candidate questions generated before MMR selection
MMR_LAMBDA = 0.8  # 0.8 = heavily favour relevance, 0.2 = penalise redundancy


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def run_node3(
    tree: RubricTree,
    workflow: WorkflowDefinition,
    round_number: int,
    llm: ChatOpenAI,
    previous_questions: Optional[list[ExamQuestion]] = None,
) -> list[ExamQuestion]:
    unresolved = tree.unresolved_leaves()
    if not unresolved:
        return []

    ablation = os.environ.get("APEX_ABLATION", "")
    if ablation == "random":
        # Ablation "random": probes target assertions in random order, not by uncertainty.
        ranked = sorted(unresolved, key=lambda n: n.id)
        random.Random(f"{round_number}:" + ",".join(n.id for n in ranked)).shuffle(ranked)
        u_map = {n.id: 1.0 for n in unresolved}
    else:
        # Deterministic entropy ranking (tool call)
        ranked = rank_by_uncertainty(unresolved)
        # Uncertainty map for RDUG scoring
        u_map = {n.id: n.uncertainty for n in unresolved}
    # Ablation "single_round": the whole probe budget is spent in one round.
    top_k, pool_size = (TOP_K * 5, POOL_SIZE * 3) if ablation == "single_round" else (TOP_K, POOL_SIZE)
    # A reduced-budget configuration: APEX_TOP_K sets how many probes a round selects, and the
    # candidate pool keeps the 2:1 ratio to the selection that the default budget uses.
    if os.environ.get("APEX_TOP_K"):
        top_k = max(1, int(os.environ["APEX_TOP_K"]))
        pool_size = 2 * top_k

    # Primary assertions -- top candidates that anchor question design
    primary_k = min(pool_size, len(ranked))
    primary_text = "\n".join(
        f"  {i + 1}. [{n.id}] uncertainty={n.uncertainty:.3f} | {n.assertion}"
        for i, n in enumerate(ranked[:primary_k])
    )

    # Full unresolved list for secondary targeting
    all_text = "\n".join(
        f"  [{n.id}] {n.assertion}"
        for n in ranked
    )

    if previous_questions:
        prev_text = "\n".join(
            f"  - {q.task_description[:120]}" for q in previous_questions
        )
    else:
        prev_text = "  (none — this is the first round)"

    prompt = PROMPT.format(
        pool_size=pool_size,
        workflow_summary=workflow.to_summary(),
        primary_assertions=primary_text,
        all_assertions=all_text,
        previous_tasks=prev_text,
        round=round_number,
        n="{n}",
    )
    response = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    raw = _strip_fences(response.content)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    pool: list[ExamQuestion] = [
        ExamQuestion(
            id=eq.get("id") or f"eq_r{round_number}_{uuid.uuid4().hex[:6]}",
            task_description=eq["task_description"],
            target_assertion_ids=eq.get("target_assertion_ids", []),
            expected_behavior=eq.get("expected_behavior", ""),
        )
        for eq in data.get("exam_questions", [])
    ]

    if not pool:
        return []

    # MMR selection: pick TOP_K from pool maximising RDUG relevance with
    # light redundancy penalty (λ=0.8)
    return mmr_select(pool, k=top_k, u_map=u_map, lambda_=MMR_LAMBDA)
