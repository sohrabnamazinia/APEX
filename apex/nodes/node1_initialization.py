import json
import uuid
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import RubricNode, RubricTree, WorkflowDefinition

SYSTEM = """You are an expert evaluator of LLM-based agentic workflows specializing in diagnostic rubric construction.

You build hierarchical rubric trees grounded in the formal workflow model W = (G, T, C) where:
  G = workflow graph (agents, directed edges, roles)
  T = task specification (goal, constraints, success criteria)
  C = execution context (internal memory, external tools)

Your rubrics must be diagnostic: structured to reveal WHERE weaknesses originate across agents and coordination boundaries, not merely WHETHER the workflow succeeds overall."""

PROMPT = """Construct an initial hierarchical rubric tree for the agentic workflow described below.

{workflow_summary}

CONSTRUCTION RULES:
1. Root: a single top-level assertion about overall workflow quality
2. Level-1 subtrees: one per agent role (e.g. planner, coder, verifier) PLUS one for inter-agent coordination
3. Each level-1 node has 2-4 direct leaf assertions
4. Leaf assertions must be:
   - Specific and directly observable from agent execution traces
   - Grounded in this workflow's structure and task domain
   - Covering both correct behavior and realistic failure modes
   - Balanced — do not over-concentrate assertions on any single component
5. ALL confidence values = 0.5 (no evidence yet, maximum uncertainty)
6. Node IDs must be unique snake_case strings

OUTPUT: valid JSON only — no markdown fences, no prose, no extra keys.

{{
  "rubric_tree": {{
    "id": "root",
    "assertion": "...",
    "confidence": 0.5,
    "evidence": [],
    "children": [
      {{
        "id": "...",
        "assertion": "...",
        "confidence": 0.5,
        "evidence": [],
        "children": [
          {{
            "id": "...",
            "assertion": "...",
            "confidence": 0.5,
            "evidence": [],
            "children": []
          }}
        ]
      }}
    ]
  }}
}}"""


def _parse_node(data: dict, parent_id: Optional[str], depth: int) -> RubricNode:
    node = RubricNode(
        id=data.get("id") or str(uuid.uuid4())[:8],
        assertion=data["assertion"],
        confidence=float(data.get("confidence", 0.5)),
        evidence=data.get("evidence", []),
        parent_id=parent_id,
        depth=depth,
    )
    for child_data in data.get("children", []):
        child = _parse_node(child_data, node.id, depth + 1)
        node.children.append(child)
    return node


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def run_node1(workflow: WorkflowDefinition, llm: ChatOpenAI) -> RubricTree:
    prompt = PROMPT.format(workflow_summary=workflow.to_summary())
    response = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    raw = _strip_fences(response.content)
    data = json.loads(raw)
    root = _parse_node(data["rubric_tree"], None, 0)
    return RubricTree(root=root)
