"""axe.compile -- Natural-Language Agentic Workflow Compilation.

Translates a plain-English description of a multi-agent workflow (nodes, relationships,
tool permissions, goal, stopping behavior) into a validated, typed, editable workflow
`W=(G,T,C)` in one compiler LLM call. Structural correctness (unique ids, connectivity,
entry/terminal nodes, goal coverage, tool permissions drawn only from the available set)
is the compiler's responsibility; ambiguities/assumptions are surfaced as metadata rather
than silently guessed.

Compilation can also be INTERACTIVE: when `ask` is supplied, the compiler first inspects the
description for decisions it cannot make safely on its own (how many units, who may write,
which topology, when the workflow stops) and asks the user those questions before compiling.
A guessed topology or a missed unit silently changes units(W) -- and therefore what can be
diagnosed -- so asking is cheaper than compiling the wrong workflow.

The compiled workflow is reusable: compile once, then `axe.execute(W, task_input)` many
times with different task inputs.
"""
from __future__ import annotations

from typing import Any, Optional

from apex.models import (
    AgentNode,
    ExecutionContext,
    TaskSpec,
    WorkflowDefinition,
    WorkflowGraph,
)
from axe import log
from axe._llm import complete, parse_json
from axe.workflow import CompiledWorkflow, CompilerMetadata

_COMPILE_SYSTEM = """You are a multi-agent workflow compiler. You translate a natural-language
description of an agentic workflow into a strict, executable specification.

Rules you MUST follow:
- Each node is exactly ONE LLM-based decision unit with a unique id, a role, and a concrete
  system_prompt telling it precisely how to behave.
- Assign every responsibility implied by the goal to some node (full goal coverage).
- Edges are directed and express who hands off / communicates with whom. The graph must be
  connected with a clear entry node and at least one terminal node; no orphan nodes.
- Give each node ONLY tools drawn from the provided available-tools list (or none). Never
  invent tools.
- Choose topology: "chain" (a single topological pass, for pipelines) or "graph" (a mesh
  where every node acts each round up to max_iterations, for collaborative teams).
- If anything is ambiguous or you had to assume something, record it in metadata rather than
  guessing silently.

Respond with valid JSON only — no prose, no markdown."""

_COMPILE_PROMPT = """WORKFLOW DESCRIPTION (natural language):
{description}

AVAILABLE TOOLS (node tool permissions may only use these names):
{tools}

Produce the workflow as JSON only:
{{
  "topology": "chain" | "graph",
  "max_iterations": 1,
  "task": {{
    "goal": "one-sentence overall goal of the workflow",
    "constraints": ["..."],
    "success_criteria": ["..."]
  }},
  "context": {{
    "internal": {{"memory_type": "shared"}},
    "external": {{"tools": ["...names of tools the workflow uses..."]}}
  }},
  "nodes": [
    {{
      "id": "unique_snake_case_id",
      "role": "planner | coder | verifier | ... ",
      "description": "short description of the node's job",
      "system_prompt": "full instructions defining exactly how this node behaves",
      "tools": ["only names from AVAILABLE TOOLS, or empty"]
    }}
  ],
  "edges": [
    {{"from": "node_id", "to": "node_id", "relation": "hands_off_to | collaborates_with | supervises"}}
  ],
  "metadata": {{
    "assumptions": ["assumptions you made"],
    "warnings": ["anything the user should double-check"],
    "ambiguities": ["parts of the description that were unclear"]
  }}
}}"""


_CLARIFY_SYSTEM = """You are a multi-agent workflow compiler talking to the person who described the
workflow. Before compiling, you identify what you genuinely cannot decide from their description.

Ask ONLY about decisions that would change the resulting workflow's structure — how many units there
are and what each is responsible for, who is allowed to write to the shared artifact (tool
permissions), who communicates with whom, whether units act in sequence or all act each round, and
when the workflow stops. Never ask about wording, style, or anything you can reasonably default.

Ask nothing if the description already settles these. Be brief: at most 4 questions, one line each,
each with a concrete suggested default so the user can simply accept it."""

_CLARIFY_PROMPT = """WORKFLOW DESCRIPTION (natural language):
{description}

AVAILABLE TOOLS: {tools}

Respond with valid JSON only:
{{
  "questions": [
    {{"question": "one specific question", "suggested_default": "what you would assume otherwise"}}
  ]
}}
Return an empty list if the description is already unambiguous."""


def clarify(description: str, tools: Optional[list[str]] = None, llm: Any = None) -> list[dict]:
    """Questions the compiler would need answered to compile `description` unambiguously."""
    if llm is None:
        from apex.llm import get_examiner_llm
        llm = get_examiner_llm()
    raw = complete(
        llm,
        _CLARIFY_SYSTEM,
        _CLARIFY_PROMPT.format(
            description=description.strip(),
            tools=", ".join(tools or []) if tools else "(none provided)",
        ),
    )
    try:
        data = parse_json(raw)
    except Exception:
        return []
    out = []
    for q in data.get("questions", [])[:4]:
        text = str(q.get("question", "")).strip()
        if text:
            out.append({"question": text, "suggested_default": str(q.get("suggested_default", "")).strip()})
    return out


def compile(
    description: str,
    tools: Optional[list[str]] = None,
    llm: Any = None,
    ask: Any = None,
) -> CompiledWorkflow:
    """Compile a natural-language description into a typed, editable CompiledWorkflow.

    `tools` is the set of tool names the workflow is permitted to use. `llm` should be a
    capable examiner-grade model; if omitted, the APEX examiner LLM is used.

    `ask`, if given, makes compilation interactive (human-in-the-loop): a callable taking
    (question, suggested_default) and returning the user's answer as a string. The compiler
    first asks about the decisions it cannot make safely -- unit count and responsibilities,
    who may write, topology, stopping -- and compiles from the description PLUS those answers.
    An empty answer accepts the suggested default. Pass `ask=input`-style callables for a CLI,
    or omit it entirely for fully automatic compilation.
    """
    if llm is None:
        from apex.llm import get_examiner_llm
        llm = get_examiner_llm()

    tool_names = tools or []
    log.header(f"compile · {len(description.strip())}-char spec")

    answered: list[str] = []
    if ask is not None:
        questions = clarify(description, tools=tool_names, llm=llm)
        if questions:
            log.step(f"clarifying {len(questions)} ambiguity(ies) with the user")
        for q in questions:
            reply = (ask(q["question"], q["suggested_default"]) or "").strip()
            resolved = reply or q["suggested_default"]
            if resolved:
                answered.append(f"- {q['question']} -> {resolved}")
                log.detail(f"{q['question']} -> {resolved}")
    if answered:
        description = (description.strip()
                       + "\n\nCLARIFICATIONS PROVIDED BY THE USER (authoritative — follow exactly):\n"
                       + "\n".join(answered))

    log.step("translating natural language → workflow W (1 LLM call)")
    raw = complete(
        llm,
        _COMPILE_SYSTEM,
        _COMPILE_PROMPT.format(
            description=description.strip(),
            tools=", ".join(tool_names) if tool_names else "(none provided)",
        ),
    )
    data = parse_json(raw)  # raises on malformed compiler output -- surfaced to caller

    nodes = [
        AgentNode(
            id=n["id"],
            role=n.get("role", ""),
            description=n.get("description", ""),
            system_prompt=n.get("system_prompt", ""),
            tools=[t for t in n.get("tools", []) if t in tool_names],  # enforce permissions
        )
        for n in data.get("nodes", [])
    ]
    edges = [
        {"from": e["from"], "to": e["to"], "relation": e.get("relation", "hands_off_to")}
        for e in data.get("edges", [])
        if "from" in e and "to" in e
    ]
    task_d = data.get("task", {})
    task = TaskSpec(
        goal=task_d.get("goal", ""),
        constraints=task_d.get("constraints", []),
        success_criteria=task_d.get("success_criteria", []),
    )
    ctx_d = data.get("context", {})
    context = ExecutionContext(
        internal=ctx_d.get("internal", {}),
        external=ctx_d.get("external", {}),
    )
    definition = WorkflowDefinition(
        graph=WorkflowGraph(nodes=nodes, edges=edges),
        task=task,
        context=context,
        topology=data.get("topology", "chain"),
        max_iterations=int(data.get("max_iterations", 1)),
    )
    meta_d = data.get("metadata", {})
    metadata = CompilerMetadata(
        assumptions=list(meta_d.get("assumptions", [])),
        warnings=list(meta_d.get("warnings", [])),
        ambiguities=list(meta_d.get("ambiguities", [])),
    )
    log.ok(f"compiled {len(nodes)} units: {[n.id for n in nodes]}")
    log.detail(f"topology={definition.topology}, max_iterations={definition.max_iterations}")
    log.detail(f"edges: {[(e['from'], e['to']) for e in edges]}")
    for a in metadata.assumptions:
        log.detail(f"assumption: {a}")
    for w in metadata.warnings:
        log.warn(w)
    for am in metadata.ambiguities:
        log.warn(f"ambiguity: {am}")
    log.done("workflow ready - inspect/customize, then execute")
    return CompiledWorkflow(definition=definition, metadata=metadata)
