import json
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import ExamQuestion, RubricTree, WorkflowDefinition
from apex.tools.ranking import mmr_select, rank_by_uncertainty

SYSTEM = """You are an expert exam designer for evaluating LLM-based agentic workflows.

You design targeted coding tasks that, when executed by a Planner→Coder→Verifier workflow,
produce execution traces that reveal evidence for evaluation assertions.

Each task is built around a primary assertion but naturally surfaces evidence for others too.
You must list assertions in DESCENDING RELEVANCE ORDER — the first assertion is the one
this task most directly probes, the last is the weakest connection."""

PROMPT = """Generate a pool of {pool_size} DIVERSE candidate exam question(s) for a coding workflow.

WORKFLOW:
{workflow_summary}

PRIMARY ASSERTIONS — each question must be built around one of these (most uncertain first):
{primary_assertions}

ALL UNRESOLVED ASSERTIONS — after designing each question, list ALL assertions it could
plausibly provide evidence for, in descending order of relevance to that question:
{all_assertions}

EXAM DESIGN RULES:
1. Distribute questions across different primary assertions — maximise diversity
2. Each task is a self-contained Python coding problem
3. Design each task to stress-test its primary assertion:
   - Edge-case assertion  → include tricky edge cases the verifier might miss
   - Planning assertion   → make task complex enough to require good decomposition
   - Verification assertion → introduce subtle bugs a weak verifier would pass
4. target_assertion_ids: list ALL affected assertions, PRIMARY FIRST, then others
   in descending relevance. Order matters — it is used for scoring.
5. Be generous with secondary targets — if a task involves edge cases it touches
   every edge-case assertion across all agents.
6. Write expected_behavior precisely — the judge uses this to score all targets.

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "exam_questions": [
    {{
      "id": "eq_r{round}_{n}",
      "task_description": "Implement a Python function/class ...",
      "target_assertion_ids": ["primary_id", "secondary_id_1", "secondary_id_2"],
      "expected_behavior": "The workflow should correctly ..."
    }}
  ]
}}"""

TOP_K = 1       # questions selected per round after MMR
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
) -> list[ExamQuestion]:
    unresolved = tree.unresolved_leaves()
    if not unresolved:
        return []

    # Deterministic entropy ranking (tool call)
    ranked = rank_by_uncertainty(unresolved)

    # Uncertainty map for RDUG scoring
    u_map = {n.id: n.uncertainty for n in unresolved}

    # Primary assertions — top candidates that anchor question design
    primary_k = min(POOL_SIZE, len(ranked))
    primary_text = "\n".join(
        f"  {i + 1}. [{n.id}] uncertainty={n.uncertainty:.3f} | {n.assertion}"
        for i, n in enumerate(ranked[:primary_k])
    )

    # Full unresolved list for secondary targeting
    all_text = "\n".join(
        f"  [{n.id}] {n.assertion}"
        for n in ranked
    )

    prompt = PROMPT.format(
        pool_size=POOL_SIZE,
        workflow_summary=workflow.to_summary(),
        primary_assertions=primary_text,
        all_assertions=all_text,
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
    return mmr_select(pool, k=TOP_K, u_map=u_map, lambda_=MMR_LAMBDA)
