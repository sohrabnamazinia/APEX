"""Acting on a diagnosis: repair the unit APEX localized.

A localization is only worth something if acting on it helps. Given a workflow and the
units APEX flagged, together with the evidence behind them, this proposes a targeted
change to those units and returns the repaired workflow:

  * an AGENT is repaired by rewriting its system prompt;
  * a TOOL is repaired by restoring it to the units whose role needs it;
  * a CHANNEL is repaired by restoring the flow of work between its endpoints;
  * MEMORY is repaired by removing whatever is corrupting what it carries.

The repairer never sees which unit was perturbed: it works from the diagnosis alone,
which is what makes the guided-versus-blind comparison meaningful. `blind_repair` is the
control -- the same rewriting budget spent without a diagnosis to aim it.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

SYSTEM = """You repair LLM-based agentic workflows.

You are given a workflow -- its agents with their instructions and tool permissions, the channels
between them, the shared memory, and the tools they act through -- and a diagnosis naming the units
believed to be weak, with the evidence behind that belief.

Propose the smallest change that would fix the named units. Rewrite an agent's instructions only to
address the specific weakness described; do not rewrite the workflow's purpose, do not add new
agents, and do not touch units the diagnosis does not name. A good repair is one another engineer
would recognise as addressing exactly the problem reported.

Choose the action by the kind of unit you repair:
- an AGENT (e.g. agent2): "rewrite_prompt", giving its full replacement instructions;
- a CHANNEL between two agents (an id such as "agent1<->agent2"): "restore_channel", with that id
  as the unit, so work flows between the two agents again;
- the shared MEMORY ("memory"): "reset_memory";
- a TOOL (e.g. a tool id such as create_code): "grant_tool", naming the agents whose role needs it."""

PROMPT = """WORKFLOW:
{workflow}

DIAGNOSIS (units believed weak, most likely first):
{diagnosis}

Respond with valid JSON only:
{{
  "repairs": [
    {{
      "unit": "unit id from the diagnosis",
      "action": "rewrite_prompt" | "grant_tool" | "restore_channel" | "reset_memory",
      "system_prompt": "the full replacement prompt (only for rewrite_prompt)",
      "tool": "tool name (only for grant_tool)",
      "agents": ["ids of the agents whose role needs that tool (only for grant_tool)"],
      "explanation": "one sentence: what was wrong and what this change does"
    }}
  ]
}}"""


def _describe(wf) -> str:
    lines = [f"topology: {getattr(wf, 'topology', 'chain')}"]
    for n in wf.graph.nodes:
        lines.append(f"- agent {n.id} ({n.role}), tools={list(n.tools) or 'none'}")
        lines.append(f"    instructions: {(n.system_prompt or n.description)[:400]}")
    # Deliberately NOT described: injected configuration (blocked channels, memory fault
    # settings). The repairer must work from the diagnosis, as it would in the wild, and
    # the blind control must not be able to read the weakness off the description.
    for e in wf.graph.edges:
        src, dst = (e.get("from"), e.get("to")) if isinstance(e, dict) else (e.source, e.target)
        lines.append(f"- channel {src}->{dst}")
    lines.append("- shared memory carries every unit's output to the later units")
    return "\n".join(lines)


def _describe_diagnosis(unit_scores: dict, ranked: list) -> str:
    lines = []
    for unit in ranked:
        info = unit_scores.get(unit, {})
        lines.append(f"- {unit} [{info.get('kind', '?')}] score={info.get('net', 0):+.3f}")
        for a in info.get("assertions", []):
            lines.append(f"    held in {a.get('n_holds', 0):.0f}/{a.get('n_verdicts', 0)} probes"
                         f" | {a['assertion']}")
    return "\n".join(lines) or "(no units flagged)"


def repair(wf, unit_scores: dict, ranked: list, llm: Any) -> tuple:
    """Return (repaired workflow, list of applied repairs). The input is left untouched."""
    if not ranked:
        return wf, []

    response = llm.invoke([
        SystemMessage(content=SYSTEM),
        HumanMessage(content=PROMPT.format(workflow=_describe(wf),
                                           diagnosis=_describe_diagnosis(unit_scores, ranked))),
    ])
    raw = re.sub(r"^```(?:json)?|```$", "", str(response.content).strip(), flags=re.M).strip()
    try:
        proposed = json.loads(raw).get("repairs", [])
    except json.JSONDecodeError:
        return wf, []

    fixed, applied = _apply_with_notes(wf, proposed)
    return fixed, applied


def blind_repair(wf, llm: Any, units: Optional[list] = None) -> tuple:
    """Control condition: repair without a diagnosis to aim it.

    Every agent's instructions are rewritten to be more careful. This spends a comparable
    budget to a guided repair, so the comparison isolates the value of knowing WHERE the
    weakness is rather than the value of editing the workflow at all.
    """
    fixed = copy.deepcopy(wf)
    applied = []
    for n in fixed.graph.nodes:
        response = llm.invoke([
            SystemMessage(content=SYSTEM),
            HumanMessage(content=(
                "Rewrite this agent's instructions so that it performs its role more reliably. "
                "Keep its role and purpose unchanged.\n\n"
                f"agent {n.id} ({n.role}), tools={list(n.tools) or 'none'}\n"
                f"instructions: {n.system_prompt or n.description}\n\n"
                'Respond with valid JSON only: {"system_prompt": "..."}')),
        ])
        raw = re.sub(r"^```(?:json)?|```$", "", str(response.content).strip(), flags=re.M).strip()
        try:
            new_prompt = json.loads(raw).get("system_prompt")
        except json.JSONDecodeError:
            continue
        if new_prompt:
            n.system_prompt = new_prompt
            applied.append({"unit": n.id, "action": "rewrite_prompt", "explanation": "blind"})
    return fixed, applied


def unguided_repair(wf, llm: Any) -> tuple:
    """Control condition: the same repairer and the same budget, but no diagnosis.

    The repairer is told the workflow underperforms and must itself decide which unit to
    fix from the workflow description alone. Comparing this with `repair` isolates the
    value of the localization: both conditions may make the same kinds of change.
    """
    response = llm.invoke([
        SystemMessage(content=SYSTEM),
        HumanMessage(content=PROMPT.format(
            workflow=_describe(wf),
            diagnosis=("(no diagnosis is available: the workflow is known to underperform, "
                       "but which unit is weak is unknown. Choose the unit you believe is most "
                       "likely weak and repair it.)"))),
    ])
    raw = re.sub(r"^```(?:json)?|```$", "", str(response.content).strip(), flags=re.M).strip()
    try:
        proposed = json.loads(raw).get("repairs", [])[:1]
    except json.JSONDecodeError:
        return wf, []
    unit = proposed[0].get("unit", "") if proposed else ""
    return _apply(wf, proposed), [{"unit": unit, "action": p.get("action", "")} for p in proposed]


def _apply_with_notes(wf, proposed: list) -> tuple:
    fixed = copy.deepcopy(wf)
    applied = []
    for r in proposed:
        unit, action = r.get("unit", ""), r.get("action", "")
        note = {"unit": unit, "action": action, "explanation": r.get("explanation", "")}

        if action == "rewrite_prompt" and r.get("system_prompt"):
            for n in fixed.graph.nodes:
                if n.id == unit:
                    # Repairing an agent re-provisions it with the new instructions, so any
                    # defect in the agent itself (not only in its prompt) is replaced too.
                    n.system_prompt = r["system_prompt"]
                    if getattr(n, "fault", None):
                        n.fault = None
                    applied.append(note)

        elif action == "grant_tool":
            tool = r.get("tool") or unit          # a tool unit repairs to itself
            # Grant only to the agents the repair names. Granting a write tool to every
            # agent would change the workflow well beyond the reported weakness -- with
            # create_code held by all three, any of them could overwrite the others.
            targets = [a for a in (r.get("agents") or []) if isinstance(a, str)]
            granted = []
            for n in fixed.graph.nodes:
                if n.id in targets and tool not in n.tools:
                    n.tools = list(n.tools) + [tool]
                    granted.append(n.id)
            if granted:
                applied.append({**note, "tool": tool, "agents": granted})

        elif action == "restore_channel":
            endpoints = re.split(r"<->|->", unit)
            for n in fixed.graph.nodes:
                if n.id in endpoints and getattr(n, "blocked_from", None):
                    n.blocked_from = [b for b in n.blocked_from if b not in endpoints]
            applied.append(note)

        elif action == "reset_memory":
            internal = dict(fixed.context.internal or {})
            internal.pop("fault", None)
            fixed.context.internal = internal
            applied.append(note)

    return fixed, applied


def _apply(wf, proposed: list):
    return _apply_with_notes(wf, proposed)[0]
