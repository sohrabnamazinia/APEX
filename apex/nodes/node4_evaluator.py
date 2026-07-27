import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import APEXRound, ExamQuestion, RubricNode, RubricTree, Trajectory, WorkflowDefinition
from apex.tools.belief_update import EMA_ALPHA, apply_ema_update

GAMMA = 0.5  # position decay — same γ as RDUG in ranking
from apex.tools.ranking import normalized_uncertainties
from target_workflow.executor import execute_workflow

SYSTEM = """You are an expert judge evaluating an LLM-based agentic workflow.

You analyze complete execution trajectories — every agent message, tool call, and output produced by the workflow's units — to assess whether specific evaluation assertions hold.

You are rigorous and evidence-based:
- Scores must be grounded in observable trajectory content only
- Surface-level plausibility is not enough: assess correctness, completeness, and quality critically
- Judge whether each unit actually did its job, not just whether the final output looks plausible
- Identify which specific workflow component (by its unit id) is most associated with each assertion"""

PROMPT = """Evaluate the following assertions about an agentic workflow based on its execution trajectory.

WORKFLOW UNDER EXAMINATION:
Goal: {workflow_goal}
Components (attribute each assertion to one of these unit ids): {components}
A component may also be a handoff edge between two units (e.g. "unitA→unitB"), a memory module, or a tool, when the trajectory implicates it.

EXAM TASK GIVEN TO THE WORKFLOW:
{task_description}

EXPECTED CORRECT BEHAVIOR:
{expected_behavior}

FULL EXECUTION TRAJECTORY:
{trajectory}

ASSERTIONS TO EVALUATE:
{assertions_text}

SCORING SCALE:
  0.9-1.0  Strong evidence the assertion HOLDS (correct, complete behavior observed)
  0.6-0.8  Moderate evidence it holds (mostly correct, minor gaps)
  0.4-0.6  Ambiguous — insufficient or mixed evidence
  0.2-0.4  Moderate evidence it FAILS (gaps or errors observed)
  0.0-0.2  Strong evidence it fails (clear failure or omission observed)

IMPORTANT — both extremes are informative, not just high scores:
- If you observe CLEAR SUPPORT for an assertion, score it 0.9-1.0 confidently.
  Do not hedge toward 0.5 out of caution.
- If you observe CLEAR CONTRADICTION or failure, score it 0.0-0.2 confidently.
  A definitive low score is just as valuable as a high one — both resolve uncertainty.
- Only score 0.4-0.6 when evidence is genuinely mixed or absent.
  Avoid clustering near 0.5 — that means no information was gained.

For each assertion:
- Cite a specific quote or observation from the trajectory as evidence
- Name the most associated workflow component (one of the unit ids listed above, or an edge/memory/tool)

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "evaluations": [
    {{
      "assertion_id": "node_id",
      "score": 0.0,
      "evidence": "direct quote or specific observation from trajectory",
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


def run_node4(
    exam_questions: list[ExamQuestion],
    tree: RubricTree,
    round_number: int,
    examiner_llm: ChatOpenAI,
    workflow_llm: ChatOpenAI,
    workflow: WorkflowDefinition,
) -> APEXRound:
    trajectories: list[Trajectory] = []
    all_updates: dict[str, float] = {}

    # Derive the attributable components from W itself (no hard-coded agent names /
    # domain), so node 4 judges any workflow AXE runs, not just Planner→Coder→Verifier.
    components_desc = ", ".join(
        f"{n.id} ({n.role})" for n in workflow.graph.nodes
    ) or "(no named units)"
    workflow_goal = workflow.task.goal or "(unspecified)"

    for exam in exam_questions:
        # Tool call: workflow execution via AXE — runs whatever topology W describes
        trajectory = execute_workflow(exam, workflow, workflow_llm)
        trajectories.append(trajectory)

        # Build position index from the ordered target list (position 0 = primary)
        position_of: dict[str, int] = {
            aid: i for i, aid in enumerate(exam.target_assertion_ids)
        }

        target_nodes: list[RubricNode] = []
        for aid in exam.target_assertion_ids:
            node = tree.get(aid)
            if node:
                target_nodes.append(node)

        if not target_nodes:
            continue

        assertions_text = "\n".join(
            f"  [{n.id}] {n.assertion}" for n in target_nodes
        )

        prompt = PROMPT.format(
            workflow_goal=workflow_goal,
            components=components_desc,
            task_description=exam.task_description,
            expected_behavior=exam.expected_behavior,
            trajectory=trajectory.to_text(),
            assertions_text=assertions_text,
        )
        response = examiner_llm.invoke(
            [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
        )
        raw = _strip_fences(response.content)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        for ev in data.get("evaluations", []):
            aid = ev.get("assertion_id")
            if not aid:
                continue
            score = float(ev.get("score", 0.5))
            evidence = ev.get("evidence", "")
            components = ev.get("associated_components", [])

            node = tree.get(aid)
            if not node:
                continue

            # Tool call: position-weighted EMA belief update
            # alpha decays by γ^i so the primary assertion (i=0) gets full
            # update strength and secondary assertions get progressively less.
            pos = position_of.get(aid, len(exam.target_assertion_ids))
            weighted_alpha = EMA_ALPHA * (GAMMA ** pos)
            apply_ema_update(node, score, alpha=weighted_alpha)

            if evidence:
                node.evidence.append(f"[Round {round_number}] {evidence}")
            for c in components:
                if c not in node.components:
                    node.components.append(c)

            all_updates[aid] = score

    tree.sync_internal_confidences()

    # Normalize uncertainty across all current leaves so downstream reporting
    # always works on a [0,1] scale relative to the current belief state.
    # This does NOT change confidence values or affect ranking order.
    all_leaves = tree.all_leaves()
    norm_u = normalized_uncertainties(all_leaves)
    for leaf in all_leaves:
        leaf._normalized_uncertainty = norm_u.get(leaf.id, leaf.uncertainty)

    return APEXRound(
        round_number=round_number,
        exam_questions=exam_questions,
        trajectories=trajectories,
        assertion_updates=all_updates,
    )
