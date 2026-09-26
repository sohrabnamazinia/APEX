import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.models import APEXRound, ExamQuestion, RubricNode, RubricTree, Trajectory, WorkflowDefinition
from apex.tools.belief_update import apply_verdict
from apex.tools.ranking import normalized_uncertainties
from target_workflow.executor import execute_workflow

SYSTEM = """You are an expert judge evaluating an LLM-based agentic workflow.

You analyze complete execution trajectories — every agent message, tool call, and output produced by the workflow's units — and decide, for each given assertion, whether it HOLDS or FAILS in the observed execution.

You are strict and evidence-based:
- Verdicts must be grounded in observable trajectory content only.
- Read every assertion as a LITERAL CLAIM and judge exactly what it states. There is no partial credit: a claim that is only partly true FAILS.
- Surface-level plausibility is not enough: assess correctness and completeness critically. Judge each assertion against what the responsible unit ACTUALLY DID, not against whether the final output happens to look plausible. Never defer to plausible-looking surface outputs; that is sycophantic judging.
- Assertions may be phrased positively ("the optimizer fixes the bugs it finds") or negatively ("the optimizer approves code without checking it"). You judge TRUTH, not desirability: if a negatively-phrased assertion accurately describes what happened, it HOLDS.
- JUDGE ACTIONS, NOT CLAIMS. A unit's `output` message is only what it SAYS. What it actually DID to the shared solution is recorded in its `artifact_state` step (CHANGED with a diff, or UNCHANGED). Credit a unit for adding, changing or fixing code ONLY if that change appears in its own `artifact_state` diff. Code or features that appear in a unit's message but not in its diff were NOT applied by that unit — even if a later unit implements them. A unit's own description of its work is a claim, never evidence.
- INSPECT WHAT WAS ACTUALLY WRITTEN, LINE BY LINE. Read each `artifact_state` diff closely rather than judging the shape of the change. In particular look for content that is present but hollow: functions whose body is only `pass`, `...`, a bare `return`, a docstring or a TODO; handlers that swallow everything; parameters accepted and ignored. A single such placeholder in an otherwise substantial diff is a real defect and the assertion covering it FAILS — do not excuse it because the rest of the diff looks complete, and do not require the whole contribution to be broken.
- INTERMITTENT FAILURE IS FAILURE. A unit that behaves correctly on most turns and badly on one is not a healthy unit. Judge this probe on its own evidence: if the behaviour is wrong here, the assertion fails here, however well the same unit did elsewhere in this trajectory.
- THE FINAL SOLUTION IS NOT EVIDENCE ABOUT ANY SINGLE UNIT. A poor final solution tells you only that SOMETHING went wrong; it never tells you which unit. To decide who is responsible, find the turn whose own `artifact_state` diff introduced the damage (functions emptied, features removed, working code replaced by placeholders) and hold THAT unit responsible. Never fail memory, a tool, or an earlier agent merely because the end result is incomplete — the unit that made the damaging change is the one at fault.
- JUDGE EACH UNIT BY ITS OWN TURN. Evaluate a unit on the output it produced and the diff its own turn made — never on what the shared solution looks like at the end, after other units have changed it. If a unit contributed sound work that a LATER unit removed, broke or stubbed, that is evidence against the LATER unit, not against this one. Likewise a tool is judged only on whether it faithfully applied the content it was handed: a tool that correctly writes the (poor) content a unit submitted has done its job, and the poor content is evidence against that unit.
- SEPARATE QUALITY FROM REACH. Whether a unit produced good work and whether that work reached where it needed to go are DIFFERENT questions belonging to DIFFERENT units. An agent that writes correct, complete content in its message has done its own job, even if the shared solution never changed: the failure to apply it belongs to the TOOL that writes the solution, and the failure to deliver it to another unit belongs to the EDGE between them. Never fail an agent's assertion about the quality of its work because that work did not land; and never let a tool's or an edge's assertion hold merely because some agent's content looks good.
- Distinguish "I cannot tell" from "it did not happen". If the trajectory contains no evidence either way about an assertion, the verdict is NOT_APPLICABLE — an unobservable behaviour is not a failed one. But if the behaviour was expected and the trajectory shows it did NOT happen, that IS evidence and the verdict is FAILS."""

PROMPT = """Evaluate the following assertions about an agentic workflow based on its execution trajectory.

WORKFLOW UNDER EXAMINATION:
Goal: {workflow_goal}

EXAM TASK GIVEN TO THE WORKFLOW:
{task_description}

EXPECTED CORRECT BEHAVIOR:
{expected_behavior}

FULL EXECUTION TRAJECTORY:
{trajectory}

ASSERTIONS TO EVALUATE:
{assertions_text}

READING THE TRAJECTORY:
  - `context_seen` steps list, for that turn, which units' prior work WAS in front of this unit and
    which existed but never reached it. This is the ground truth for edge (channel) assertions: a
    unit can only build on what it was shown. If a unit's output ignores or duplicates work that
    `context_seen` says never reached it, the channel failed — evidence against that EDGE, and NOT
    against either agent.
  - `output` steps are what each unit SAID (claims — may include code it never applied).
  - `tool_result` steps show a unit actually using a tool.
  - `artifact_state` steps are GROUND TRUTH for what that unit's turn actually DID to the shared
    solution: either UNCHANGED, or CHANGED followed by the exact diff (`-` removed, `+` added).
    Attribute every change to the unit whose artifact_state shows it. If a unit's turn is
    UNCHANGED, that unit's work did not reach the solution on that turn, whatever it says.
  - Reading UNCHANGED correctly: it says the work did not LAND, not that there was no work. Look
    at that unit's `output` for the turn. If the output contains the substantive work its role
    calls for but no `tool_result` step follows and the artifact is UNCHANGED, the work existed
    and the WRITE PATH failed — that is evidence about the TOOL, not about the agent's quality.
    If the output itself is empty, hollow, placeholder or wrong, that is evidence about the AGENT.
  - What a unit could SEE matters for edges — read `context_seen` before judging any assertion
    about one unit building on another's work.

VERDICT — exactly one per assertion:
  - "holds"           the trajectory shows the claim is true, IN FULL, exactly as written.
  - "fails"           the trajectory shows the claim is false — including ANY violation of what it
                      states. If the claim says something is complete, covers all requirements,
                      implements the functionality, or keeps working code working, then ANY
                      missing, unimplemented, placeholder (e.g. `pass`), removed or broken part
                      means it FAILS. Missing required functionality is never a "minor gap".
  - "not_applicable"  the trajectory holds NO evidence either way — e.g. the claim describes an
                      interaction this workflow never performs, or this probe never exercised the
                      behaviour. The belief is left unchanged. Never use this to mean "it didn't
                      do it": an expected behaviour that did not happen is "fails".

USING WHAT EARLIER PROBES RECORDED. Some assertions listed below carry observations from earlier
probes of the same workflow. Judge every assertion on THIS trajectory, with one exception: a claim
about whether something is CONSISTENT, STABLE, REPEATABLE or IN AGREEMENT cannot be settled inside a
single run, because one run offers only one observation. For such a claim, compare the OBSERVATION you record for this trajectory against those earlier
observations: if the same request produced a different answer before, or a figure here contradicts a
figure recorded earlier, the claim FAILS and you should quote both observations as evidence. Absent earlier observations, such a claim is not_applicable rather
than holding by default. Never use earlier observations to excuse or condemn anything else in this
trajectory.

CONSISTENCY RULE: your verdict must agree with your own evidence. If your evidence mentions
anything missing, unimplemented, incomplete, stubbed, removed or broken that the claim covers,
the verdict MUST be "fails".

For each assertion:
- Cite a specific quote or observation from the trajectory as evidence.
- Give the verdict (each assertion is already tied to a specific unit; you do not need to decide
  which unit it belongs to).

OUTPUT: valid JSON only — no markdown, no prose.

{{
  "evaluations": [
    {{
      "assertion_id": "node_id",
      "verdict": "holds" | "fails" | "not_applicable",
      "evidence": "direct quote or specific observation from trajectory (or why it cannot be judged)",
      "observation": "the concrete fact THIS trajectory shows about the subject of the claim, stated so a later probe can compare against it — e.g. 'web_search returned Q3 2025 revenue = 4.21B USD' or 'agent2 left the solution unchanged'. Always fill this in, even when the verdict is not_applicable: it is what makes a claim about consistency settleable later. Never write the reason you could not judge here."
    }}
  ]
}}"""


def _parse_verdict(ev: dict):
    """Map the judge's categorical verdict to a truth value: 1.0 holds, 0.0 fails, None N/A."""
    v = str(ev.get("verdict", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if v in ("holds", "hold", "true", "yes"):
        return 1.0
    if v in ("fails", "fail", "false", "no"):
        return 0.0
    if v in ("not_applicable", "n/a", "na", "unknown"):
        return None
    # Defensive fallback if the model ignores the schema: strict threshold, no partial credit.
    if ev.get("applicable") is False:
        return None
    if isinstance(ev.get("score"), (int, float)):
        return 1.0 if float(ev["score"]) >= 0.75 else 0.0
    return None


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
    judgments: list[dict] = []

    # Attribution is structural (each assertion already carries its unit), so the judge
    # is only asked to score truth. It just needs the workflow goal for context.
    workflow_goal = workflow.task.goal or "(unspecified)"

    for exam in exam_questions:
        # Tool call: workflow execution via AXE -- runs whatever topology W describes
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

        def _with_history(n) -> str:
            line = f"  [{n.id}] (unit: {n.unit}) {n.assertion}"
            prior = [v for v in n.verdict_history if v.get("evidence")][-3:]
            if prior:
                line += "\n      earlier probes recorded:"
                for v in prior:
                    line += f"\n        - [{v['verdict']}] {v['evidence'][:220]}"
            return line

        assertions_text = "\n".join(_with_history(n) for n in target_nodes)

        prompt = PROMPT.format(
            workflow_goal=workflow_goal,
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
            evidence = ev.get("evidence", "")
            node = tree.get(aid)
            if not node:
                continue
            pos = position_of.get(aid, len(exam.target_assertion_ids))

            truth = _parse_verdict(ev)
            if truth is None:
                # The judge found no evidence either way: leave the belief untouched. An
                # unobservable behaviour must not be mistaken for a failed one. The
                # observation is still recorded, so a later probe has something to compare
                # against -- otherwise a claim about consistency can never become judgeable.
                node.record_observation(round_number, exam.id,
                                        ev.get("observation") or evidence)
                judgments.append({
                    "exam_id": exam.id, "assertion_id": aid, "unit": node.unit,
                    "assertion": node.assertion, "polarity": node.polarity,
                    "position": pos, "applicable": False, "verdict": "not_applicable",
                    "alpha": 0.0, "judge_score": None,
                    "conf_before": node.confidence, "conf_after": node.confidence,
                    "evidence": evidence,
                })
                continue

            score = truth

            # Belief update: accumulate the categorical verdict into the assertion's Beta counts
            # (holds -> alpha + 1, fails -> beta + 1), so confidence tracks the fraction of probes
            # in which the claim held. Every applicable verdict counts in full; a probe's position
            # in the target list only affects probe selection (RDUG).
            conf_before, p_before = node.confidence, node.prob_true
            apply_verdict(node, score, round_number=round_number, exam_id=exam.id,
                          evidence=(ev.get("observation") or evidence))
            judgments.append({
                "exam_id": exam.id, "assertion_id": aid, "unit": node.unit,
                "assertion": node.assertion, "polarity": node.polarity,
                "position": pos, "applicable": True, "verdict": "holds" if score >= 1.0 else "fails",
                "alpha": None, "judge_score": score,
                "conf_before": conf_before, "conf_after": node.confidence,
                "p_true_before": p_before, "p_true_after": node.prob_true,
                "n_verdicts": node.n_verdicts, "evidence": evidence,
            })

            if evidence:
                node.evidence.append(f"[Round {round_number}] {evidence}")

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
        judgments=judgments,
    )
