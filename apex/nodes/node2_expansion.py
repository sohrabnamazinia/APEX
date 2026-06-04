import json
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import RubricNode, RubricTree, WorkflowDefinition

SYSTEM = """You are an expert evaluator refining a hierarchical evaluation rubric for an LLM-based agentic workflow.

You receive uncertain, broad leaf assertions and decompose them into more specific, directly observable child assertions.
Your decompositions must be principled: children collectively cover the parent with no gaps and no redundancy."""

PROMPT = """The rubric for evaluating this workflow contains broad leaf assertions that are too vague for direct examination.
Refine them by expanding each into precise child assertions.

WORKFLOW:
{workflow_summary}

BROAD LEAF NODES TO EXPAND:
{leaves_json}

EXPANSION RULES:
1. Decompose each node into exactly 2-3 more specific child assertions
2. Children must be directly observable from agent execution traces (messages, code, verdicts)
3. Children must collectively cover the full meaning of the parent — no scope gaps, no overlap
4. Keep children tightly grounded in this workflow's task domain and agent roles
5. If a node is already specific enough, signal this with action "no_expansion_needed"
6. All child confidence values = 0.5

RESPONSE FORMAT: valid JSON only — no markdown, no prose.

Choose one of these two response shapes:

Shape A — expansions available:
{{
  "action": "expand",
  "expansions": [
    {{
      "parent_id": "existing_node_id",
      "children": [
        {{
          "id": "new_unique_snake_id",
          "assertion": "specific, observable claim",
          "confidence": 0.5,
          "evidence": []
        }}
      ]
    }}
  ]
}}

Shape B — nothing to expand (all nodes already specific enough):
{{
  "action": "no_expansion_needed"
}}"""

EXPANSION_UNCERTAINTY_THRESHOLD = 0.45
MAX_DEPTH = 3


def _eligible_for_expansion(tree: RubricTree) -> list[RubricNode]:
    return [
        n for n in tree.unresolved_leaves()
        if n.uncertainty >= EXPANSION_UNCERTAINTY_THRESHOLD and n.depth < MAX_DEPTH
    ]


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

    eligible = _eligible_for_expansion(tree)
    if not eligible:
        return tree, False  # nothing to expand this round; proceed to node3

    leaves_json = json.dumps(
        [
            {
                "id": n.id,
                "assertion": n.assertion,
                "uncertainty": round(n.uncertainty, 4),
                "depth": n.depth,
            }
            for n in eligible
        ],
        indent=2,
    )

    prompt = PROMPT.format(
        workflow_summary=workflow.to_summary(),
        leaves_json=leaves_json,
    )
    response = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    raw = _strip_fences(response.content)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return tree, False

    action = data.get("action", "expand")

    if action == "no_expansion_needed":
        return tree, False

    if action == "expand":
        for expansion in data.get("expansions", []):
            parent = tree.get(expansion["parent_id"])
            if parent is None:
                continue
            for child_data in expansion.get("children", []):
                child = RubricNode(
                    id=child_data.get("id") or str(uuid.uuid4())[:8],
                    assertion=child_data["assertion"],
                    confidence=0.5,
                    evidence=[],
                    parent_id=parent.id,
                    depth=parent.depth + 1,
                )
                parent.children.append(child)

    return tree, False
