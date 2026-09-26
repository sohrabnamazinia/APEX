import json
import os
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import RubricNode, RubricTree, WorkflowDefinition
from apex.nodes.node1_initialization import execution_model

SYSTEM = """You are an expert evaluator steering the examination of an LLM-based agentic workflow.

For each open assertion you see the verdicts it has received so far and the judge's evidence, and you
decide what the examination should do with it next: RESOLVE it (the evidence is conclusive — further
probing would not change the answer), EXPAND it into sharper child assertions (it bundles distinct
behaviours, which is why the verdicts disagree), or KEEP PROBING it (it is a single behaviour whose
evidence is still thin).

You are conservative on both sides: you do not resolve an assertion on weak or contradictory
evidence, and you do not split an assertion that is already one precise behaviour."""

PROMPT = """You are steering the examination of this workflow. Decide what to do next with each open
assertion below.

WORKFLOW:
{workflow_summary}

HOW THIS WORKFLOW ACTUALLY EXECUTES (ground every child assertion in this — never assume more):
{execution_model}

OPEN ASSERTIONS (with every verdict received so far and the judge's evidence):
{leaves_json}

DECIDE, PER ASSERTION, EXACTLY ONE OF:
  - "resolve"  the verdicts so far settle it: they agree with each other and the evidence is
               specific and conclusive. Give `holds`: true if the assertion is TRUE of this
               workflow, false if it is FALSE. Resolving closes the assertion — it is never probed
               again — so do not resolve on a single weak verdict, on verdicts that disagree, or on
               evidence that says the behaviour was not observable.
  - "expand"   the verdicts disagree BECAUSE the assertion bundles distinct behaviours; split it
               into 2 (at most 3) sharper children, following the expansion rules below.
  - "probe"    it is a single precise behaviour, but the evidence is still thin or mixed. Leave it
               open for more probes; no children.

EXPANSION RULES:
1. Be conservative: decompose a node into 2 (at most 3) sharper child assertions, and only if
   the ambiguity comes from the assertion bundling distinct behaviours. If it is already a
   single precise behaviour, answer "no_expansion_needed" instead
2. Children must be directly observable from agent execution traces (messages, code, verdicts),
   and must check the QUALITY of the unit's own contribution (complete and correct), so that a
   hollow, partial or broken contribution would clearly fail them — not merely its shape
3. Children must collectively cover the full meaning of the parent — no scope gaps, no overlap
4. Keep children tightly grounded in this workflow's task domain and agent roles
5. If a node is already specific enough, signal this with action "no_expansion_needed"
6. All child confidence values = 0.5
7. Each child keeps the SAME evaluatable unit as its parent and describes THAT unit's own
   behaviour only — never another unit's skill, and never an interaction the execution model
   above does not have (e.g. no messages or reports between units that only share work)
8. `polarity`: "positive" if the child states a DESIRABLE property (true = good), "negative"
   if it states an UNDESIRABLE one (true = bad). Both phrasings are allowed; tag accurately.
9. `weight`: importance of this child for judging its unit, in (0, 1]

RESPONSE FORMAT: valid JSON only — no markdown, no prose. One entry per open assertion.

{{
  "decisions": [
    {{
      "node_id": "existing_node_id",
      "action": "resolve",
      "holds": false,
      "reason": "one sentence: why the evidence is conclusive"
    }},
    {{
      "node_id": "existing_node_id",
      "action": "expand",
      "children": [
        {{
          "id": "new_unique_snake_id",
          "assertion": "specific, observable claim",
          "polarity": "positive",
          "weight": 0.8
        }}
      ]
    }},
    {{
      "node_id": "existing_node_id",
      "action": "probe"
    }}
  ]
}}"""

# Implementation guardrails only -- NOT part of the algorithmic framework. They keep the examiner
# from being asked about assertions it cannot say anything useful about (no evidence yet) and cap
# the tree's size; every decision that matters is the examiner's.
MIN_VERDICTS_TO_DECIDE = 1
MAX_DEPTH = 3


def _open_for_decision(tree: RubricTree) -> list[RubricNode]:
    """Unresolved leaves the examiner can meaningfully decide on (i.e. that have been probed)."""
    return [n for n in tree.unresolved_leaves() if n.n_verdicts >= MIN_VERDICTS_TO_DECIDE]


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def run_node2(
    tree: RubricTree,
    workflow: WorkflowDefinition,
    budget_exhausted: bool,
    llm: ChatOpenAI,
) -> tuple[RubricTree, bool]:
    """Returns (updated_tree, should_stop).

    Stopping conditions checked before any LLM call:
      - budget exhausted
      - no unresolved leaves remain
    """
    if budget_exhausted:
        return tree, False  # skip expansion but still allow Node 3 + 4 to run
    if not tree.unresolved_leaves():
        return tree, True

    eligible = _open_for_decision(tree)
    if not eligible:
        return tree, False  # nothing probed yet this round; proceed to node3

    leaves_json = json.dumps(
        [
            {
                "id": n.id,
                "assertion": n.assertion,
                "unit": n.unit,
                "belief_holds": round(n.confidence, 3),
                "can_expand": n.depth < MAX_DEPTH,
                "verdicts": [
                    {"verdict": v["verdict"], "evidence": v["evidence"][:400]}
                    for v in n.verdict_history
                ],
            }
            for n in eligible
        ],
        indent=2,
    )

    prompt = PROMPT.format(
        workflow_summary=workflow.to_summary(),
        execution_model=execution_model(workflow),
        leaves_json=leaves_json,
    )
    response = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    raw = _strip_fences(response.content)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return tree, False

    # Backwards compatibility with the older {"action": "expand", "expansions": [...]} shape.
    decisions = data.get("decisions")
    if decisions is None:
        decisions = [
            {"node_id": e.get("parent_id"), "action": "expand", "children": e.get("children", [])}
            for e in data.get("expansions", [])
        ]

    for decision in decisions:
        parent = tree.get(decision.get("node_id"))
        if parent is None or parent.resolved:
            continue
        action = str(decision.get("action", "probe")).strip().lower()

        if action == "resolve":
            parent.resolve(bool(decision.get("holds", parent.confidence >= 0.5)),
                           reason=str(decision.get("reason", "")))
            continue
        # Ablation "flat": the rubric keeps its initial assertions; nothing is split.
        if os.environ.get("APEX_ABLATION") == "flat":
            continue
        if action != "expand" or parent.depth >= MAX_DEPTH:
            continue  # "probe": leave it open for another round

        for child_data in decision.get("children", []):
            pol = str(child_data.get("polarity", "positive")).strip().lower()
            try:
                w = min(1.0, max(0.05, float(child_data.get("weight", 1.0))))
            except (TypeError, ValueError):
                w = 1.0
            child = RubricNode(
                id=child_data.get("id") or str(uuid.uuid4())[:8],
                assertion=child_data["assertion"],
                confidence=0.5,
                evidence=[],
                # Attribution is structural: a child always belongs to its parent's unit.
                unit=parent.unit,
                unit_kind=parent.unit_kind,
                polarity=-1 if pol.startswith("neg") else 1,
                weight=w,
                parent_id=parent.id,
                depth=parent.depth + 1,
            )
            parent.children.append(child)

    return tree, False
