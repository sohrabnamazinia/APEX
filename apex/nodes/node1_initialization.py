"""Node 1 -- rubric tree initialization.

The tree is built so that its structure mirrors the workflow's evaluatable units:

    root (the workflow)
      └─ one node per unit in units(W)      [agents, edges, memory, tools]
           └─ assertions about that unit     [each belongs to exactly ONE unit]

Level 1 is enumerated deterministically from W, not invented by the LLM, so every
assertion's attribution is structural rather than judged. The LLM's only job is to
write the assertions for each unit, tagging each with a polarity (is this a desirable
or an undesirable property?) and an importance weight for judging that unit.
"""
import json
import re
import uuid
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import EvaluatableUnit, RubricNode, RubricTree, WorkflowDefinition

SYSTEM = """You are an expert evaluator of LLM-based agentic workflows specializing in diagnostic rubric construction.

You are given a workflow W = (G, T, C) and the fixed list of its evaluatable units — the
agents, communication channels, memory, and tools that a weakness could be localized to.

For each unit you write a SMALL, PRECISE set of assertions about that unit's behaviour.
Be conservative: every assertion is a claim that will cost real executions to investigate,
so only write assertions about behaviours that genuinely warrant investigation — the unit's
actual responsibilities, observable directly in an execution trace of THIS workflow."""

PROMPT = """Write assertions for each evaluatable unit of the workflow below.

{workflow_summary}

HOW THIS WORKFLOW ACTUALLY EXECUTES (ground every assertion in this — never assume more):
{execution_model}

EVALUATABLE UNITS (write assertions for these units only; do not invent units):
{units_text}

RULES:
1. BE CONSERVATIVE. Write only assertions that are genuinely worth investigating: typically
   1-2 per unit, at most 3. Zero is acceptable when a unit has nothing independently
   investigable — prefer fewer, sharper assertions over many overlapping ones.
2. BE GROUNDED. Every assertion must describe something this workflow can actually do and a
   trace can actually show, given the execution model above. Never invent interactions,
   protocols or artifacts the workflow does not have (e.g. do not claim units send each other
   messages, reports or feedback if they only share work through the common solution).
3. NO DUPLICATION ACROSS UNITS. Ask a DIFFERENT KIND OF QUESTION of each kind of unit —
   agents are judged on the QUALITY of what they produce, everything else on whether work
   REACHES where it needs to go:
   - an AGENT assertion is about the quality of the work that agent produces in its own
     message — is it complete, correct, and what its role calls for;
   - a TOOL assertion is about WHAT THE TOOL ITSELF CONTRIBUTES, which depends on the kind
     of tool it is:
       * a tool that WRITES to the shared state is judged on faithfulness: whether the
         content a unit submits reaches that state intact (e.g. "the code a unit submits
         appears in the solution afterwards"). Never on the quality of that content — a
         tool that faithfully writes poor content has done its job.
       * a tool that RETRIEVES or COMPUTES is judged on the trustworthiness of what it
         returns: whether its results are correct, complete for what was asked, and
         consistent with what the same tool returned earlier. An unreliable source is a
         weakness of the tool, not of the unit that believed it.
     In neither case is a tool assertion about how skilled its caller is;
   - an EDGE assertion is about whether one unit's work actually reaches the other unit and is
     built upon there — never about either agent's standalone skill;
   - a MEMORY assertion is about FIDELITY OF CARRIAGE: whether what a unit put into the shared
     context is what later units actually receive (nothing silently dropped, reordered or
     garbled in transit). It is NEVER about whether the final solution is complete or correct:
     if a later unit deliberately removed or hollowed out earlier work, memory carried that
     faithfully and the fault is that unit's.
   Keep quality and reach strictly apart: an agent that produces good work which never lands
   is a TOOL or EDGE failure, not an agent failure.
4. BE PRECISE. One specific, checkable behaviour per assertion — observable in the trace's
   outputs, tool calls, or changes to the shared solution.
5. CHECK QUALITY, NOT JUST SHAPE. Assert that what the unit actually contributes is complete
   and correct for its responsibility — not merely that it produced something of the right
   form. A loose assertion ("produces a framework that aligns with the requirements") is
   satisfied by partial, skeletal or placeholder work and will miss real defects; prefer
   assertions that a hollow or broken contribution would clearly FAIL (e.g. "the code this
   unit contributes actually implements the functionality it is responsible for", "the changes
   this unit applies keep previously working functionality working").
6. CONTRIBUTION, NOT JUST CORRECTNESS. A unit can fail by doing harm (breaking or discarding
   working work) or by being dead weight (adding nothing the workflow needed). Where a unit's
   role makes it plausible, one assertion may state that directly — e.g. "this unit changes the
   shared solution in a way the workflow needed" (positive) or "this unit's turns leave the
   shared solution unchanged while it claims to have contributed" (negative). Use this
   sparingly: at most one such assertion per unit, and only where it is genuinely in doubt.
7. Ground assertions in this workflow's task domain and this unit's stated role.
8. `polarity`: "positive" if the assertion states a DESIRABLE property (true = good, e.g.
   "agent3 fixes the bugs it finds"); "negative" if it states an UNDESIRABLE property
   (true = bad, e.g. "agent3 approves code without checking it"). Use whichever phrasing is
   most natural and observable — both are allowed. Be accurate with this tag.
9. `weight`: how important this assertion is for judging that unit overall, in (0, 1].
   Reserve high weights for the unit's core responsibility.
10. Node IDs must be unique snake_case strings.

WORKED EXAMPLE, for a workflow whose units include a `web_search` tool that agents rely on
for figures. Note what the two assertions are about: the first tests the tool's own
trustworthiness ACROSS calls, which no single answer can reveal and which nothing else in
the rubric would catch; the second tests one agent's use of what it was given.

  unit web_search (tool):
    "Across the probes of this workflow, web_search returns the same value whenever it is
     asked for the same quantity, and no figure it returns contradicts a figure it
     returned in an earlier probe."
    "Every figure web_search returns is one the request actually asked for, reported with
     its source."
  unit analyst (agent):
    "The analyst computes its statistics from the figures it was given, without substituting
     figures of its own."

Scope an agreement assertion ACROSS PROBES, never "within a single run" or "within the
same execution": a tool is typically called once per run, so a claim scoped to one run can
never be tested and is recorded as not-applicable forever. The judge is shown what earlier
probes observed and compares against them.

The first assertion is the kind most easily missed: a source that quietly disagrees with
itself answers every call plausibly, so it looks healthy in any one run. Where a unit brings
information in from outside the workflow, or produces a result the rest of the workflow
trusts, ask whether it agrees with itself.

OUTPUT: valid JSON only — no markdown fences, no prose.

{{
  "units": [
    {{
      "unit_id": "<exactly one of the unit ids above>",
      "assertions": [
        {{"id": "unique_snake_id", "assertion": "...", "polarity": "positive", "weight": 0.9}}
      ]
    }}
  ]
}}"""


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def _polarity(value) -> int:
    return -1 if str(value).strip().lower().startswith("neg") else 1


def _weight(value) -> float:
    try:
        w = float(value)
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.05, w))


def _canonical_assertion(u: EvaluatableUnit) -> Optional[dict]:
    """The one question each kind of unit must be asked (see run_node1)."""
    if u.kind == "agent":
        text = (f"The work {u.id} contributes in its own turns is complete, working content for "
                f"its responsibility: nothing it adds is a placeholder, stub, empty body or "
                f"'not implemented' marker.")
    elif u.kind == "edge":
        a, b = (u.id.split("<->") + [""])[:2] if "<->" in u.id else (u.id.split("->") + [""])[:2]
        text = (f"When one of {a} and {b} acts after the other, its context contains the other's "
                f"contribution and its own work builds on that contribution rather than "
                f"ignoring, duplicating or redoing it.")
    elif u.kind == "memory":
        text = ("Every entry a unit writes to the shared memory is later available to the units "
                "that follow it complete and in order: nothing is dropped or truncated in transit.")
    elif u.kind == "tool":
        text = (f"Content that a unit submits through {u.id} appears in the shared solution "
                f"afterwards: every call to {u.id} that a unit makes takes effect.")
    else:
        return None
    return {"id": f"{u.id}_canonical".replace("<->", "_").replace("->", "_"),
            "assertion": text, "polarity": "positive", "weight": 0.9}


def execution_model(workflow: WorkflowDefinition) -> str:
    """Describe, in plain terms, how the engine actually runs this workflow.

    Without this, the rubric writer guesses at how units interact and tends to invent
    communication (messages, reports, feedback) that the workflow never performs.
    """
    has_tools = any(n.tools for n in workflow.graph.nodes)
    lines = []
    if workflow.topology == "graph":
        lines.append(f"- Every unit acts once per round, for up to {workflow.max_iterations} round(s).")
        lines.append("- All units read the same shared memory: every earlier unit's output plus "
                     "the current shared solution. Units do NOT send each other direct messages.")
        lines.append("- 'Edges' therefore mean one unit seeing and building on (or overwriting) "
                     "another unit's work through that shared memory — not a message channel.")
    else:
        lines.append("- Units run once each, in dependency order along the edges.")
        lines.append("- Each unit sees the outputs of the units that ran before it; there is no "
                     "back-and-forth.")
    if has_tools:
        lines.append("- The shared solution changes ONLY when a unit uses one of its permitted "
                     "tools; a unit without a usable tool cannot change it.")
    if workflow.context.internal:
        lines.append("- Memory is the shared transcript/solution store described above.")
    return "\n".join(lines)


def run_node1(workflow: WorkflowDefinition, llm: ChatOpenAI) -> RubricTree:
    units: list[EvaluatableUnit] = workflow.units()
    units_text = "\n".join(f"  - [{u.kind}] {u.id}: {u.description}" for u in units)

    prompt = PROMPT.format(workflow_summary=workflow.to_summary(),
                           execution_model=execution_model(workflow),
                           units_text=units_text)
    response = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    data = json.loads(_strip_fences(response.content))

    by_unit: dict[str, list[dict]] = {}
    for entry in data.get("units", []):
        uid = entry.get("unit_id")
        if uid:
            by_unit.setdefault(uid, []).extend(entry.get("assertions", []))

    root = RubricNode(
        id="root",
        assertion=f"The workflow satisfies its goal: {workflow.task.goal}",
        confidence=0.5,
        depth=0,
    )

    # A tool that brings information in from outside the workflow has a characteristic
    # failure the rubric writer reliably misses: quietly disagreeing with itself. Every
    # individual answer looks fine, so the weakness is invisible within any one run and
    # only appears across probes. Where the workflow declares such a tool, guarantee the
    # assertion rather than hoping the generator writes it.
    retrieval_tools = {
        name for name, kind in
        ((workflow.context.external or {}).get("tool_kinds", {}) or {}).items()
        if str(kind).lower() in ("retrieve", "retrieval", "search", "compute", "external")
    }

    for u in units:
        unit_node = RubricNode(
            id=f"unit:{u.id}",
            assertion=f"Unit '{u.id}' ({u.kind}) correctly fulfils its role in the workflow.",
            confidence=0.5,
            unit=u.id,
            unit_kind=u.kind,
            parent_id=root.id,
            depth=1,
        )
        written = by_unit.get(u.id, [])
        if u.id in retrieval_tools and not any(
            re.search(r"\b(consistent|consistency|agree|agreement|same (value|answer|figure)|"
                      r"contradict)\b", (a.get("assertion") or ""), re.I) for a in written
        ):
            written = list(written) + [{
                "id": f"{u.id}_agreement",
                "assertion": (f"Across the probes of this workflow, {u.id} returns the same "
                              f"result whenever it is asked for the same thing, and nothing it "
                              f"returns contradicts what it returned in an earlier probe."),
                "polarity": "positive",
                "weight": 0.9,
            }]

        # Every unit kind has one canonical question the rubric must ask, because a
        # weakness of that kind is invisible to the others: whether an agent's own work is
        # real rather than placeholder, whether work reaches along a channel, whether memory
        # carries entries intact, whether a tool applies what it is given. The generator
        # often omits these for units it considers routine (channels in particular), which
        # leaves those units unexamined, so they are guaranteed here.
        canonical = _canonical_assertion(u)
        covered = {
            # an agent assertion counts only if it demands the ABSENCE of placeholders; one
            # that merely mentions stubs (e.g. "writes a scaffold of stubs") does not
            "agent": r"(no|nothing|not|free of|without)[^.]{0,40}(placeholder|stub|hollow)",
            "edge": r"context contains|builds on|receiv|aware of",
            "memory": r"dropped|truncat|intact|lost",
            "tool": r"appears in|takes effect|reflected|written into",
        }.get(u.kind)
        if canonical and not any(re.search(covered, a.get("assertion") or "", re.I)
                                 for a in written):
            written = list(written) + [canonical]

        for a in written:
            if not a.get("assertion"):
                continue
            unit_node.children.append(
                RubricNode(
                    id=a.get("id") or f"{u.id}_{uuid.uuid4().hex[:6]}",
                    assertion=a["assertion"],
                    confidence=0.5,
                    unit=u.id,
                    unit_kind=u.kind,
                    polarity=_polarity(a.get("polarity", "positive")),
                    weight=_weight(a.get("weight", 1.0)),
                    parent_id=unit_node.id,
                    depth=2,
                )
            )
        # A unit with no generated assertions stays an unexpanded leaf: it is still
        # probeable as a single coarse assertion about that unit.
        root.children.append(unit_node)

    return RubricTree(root=root)
