from langchain_openai import ChatOpenAI

from apex.localize import localize, tool_users
from apex.models import APEXOutput, APEXRound, AssertionMapping, RubricTree, WorkflowDefinition
from apex.nodes.node1_initialization import run_node1
from apex.nodes.node2_expansion import run_node2
from apex.nodes.node3_exam_generation import run_node3
from apex.nodes.node4_evaluator import run_node4
from apex.tools.ranking import avg_uncertainty

MAX_ROUNDS = 5


def run_apex(
    workflow: WorkflowDefinition,
    examiner_llm: ChatOpenAI,
    workflow_llm: ChatOpenAI,
    verbose: bool = True,
    progress=None,
    tree: "RubricTree | None" = None,
    trace=None,
) -> APEXOutput:
    """Run APEX. `verbose` gates the per-node console trace; `progress`, if given, is a
    callable(str) invoked at each round for lightweight external progress reporting."""
    _p = print if verbose else (lambda *a, **k: None)

    def _tick(msg: str) -> None:
        if progress is not None:
            progress(msg)

    import copy as _copy

    def _trace(stage: str, **payload) -> None:
        """Optional observability hook: snapshot the belief state at each stage."""
        if trace is not None:
            if "tree" in payload:
                payload["tree"] = _copy.deepcopy(payload["tree"])
            trace(stage, payload)

    if tree is None:
        _p("\n=== APEX Node 1: Initializing rubric tree ===")
        tree = run_node1(workflow, examiner_llm)
    else:
        # A prebuilt rubric was supplied so that several conditions (e.g. healthy vs
        # faulted) are examined against the SAME assertions, making their scores -- and
        # therefore their deltas -- directly comparable.
        _p("\n=== APEX Node 1: using supplied rubric tree ===")
    _print_tree_status(tree, round_number=0, verbose=verbose)
    _tick("rubric initialized")
    _trace("init", tree=tree)

    rounds: list[APEXRound] = []
    total_exams = 0
    all_previous_questions: list = []

    import os as _os
    max_rounds = 1 if _os.environ.get("APEX_ABLATION") == "single_round" else MAX_ROUNDS
    # A reduced-budget configuration: APEX_MAX_ROUNDS caps the rounds without changing how
    # many probes each round selects (unlike the single_round ablation, which spends the
    # whole budget at once).
    if _os.environ.get("APEX_MAX_ROUNDS"):
        max_rounds = max(1, int(_os.environ["APEX_MAX_ROUNDS"]))
    for round_num in range(1, max_rounds + 1):
        _p(f"\n=== APEX Node 2: Round {round_num} — expansion check ===")
        budget_exhausted = round_num == max_rounds
        tree, should_stop = run_node2(tree, workflow, budget_exhausted, examiner_llm)
        _trace("expanded", round=round_num, tree=tree)

        if should_stop:
            _p("  → Stopping condition met (budget or all leaves resolved).")
            break

        _p(f"\n=== APEX Node 3: Round {round_num} — exam generation ===")
        exams = run_node3(tree, workflow, round_num, examiner_llm, previous_questions=all_previous_questions)
        if not exams:
            _p("  → No exams generated. Stopping.")
            break

        _p(f"  → {len(exams)} exam(s) generated:")
        for eq in exams:
            _p(f"     [{eq.id}] {eq.task_description[:90]}...")

        _p(f"\n=== APEX Node 4: Round {round_num} — evaluation ===")
        apex_round = run_node4(exams, tree, round_num, examiner_llm, workflow_llm, workflow)
        rounds.append(apex_round)
        _trace("evaluated", round=round_num, tree=tree, apex_round=apex_round)
        total_exams += len(exams)
        all_previous_questions.extend(exams)

        _print_tree_status(tree, round_num, verbose=verbose)
        _tick(f"round {round_num} done")

        if not tree.unresolved_leaves():
            _p("  → All leaves resolved. Stopping.")
            break

    # Final evaluator: aggregate leaf beliefs into per-unit scores. This is the only
    # step that reads assertion polarity; the examination loop above is polarity-blind.
    tree.sync_internal_confidences()
    unit_scores = tree.unit_scores()
    for unit_id, info in unit_scores.items():
        node = tree.get(f"unit:{unit_id}")
        if node is not None:
            node.confidence = 0.5 + info["net"]

    mappings = _build_mappings(tree)
    # Standalone pick (no healthy baseline available here): lowest net score.
    culprit = localize({u: -i["net"] for u, i in unit_scores.items()},
                       {u: i["kind"] for u, i in unit_scores.items()},
                       users=tool_users(workflow))["culprit"]
    _trace("final", tree=tree, unit_scores=unit_scores)
    if verbose:
        _p(f"\n=== APEX: localized culprit = {culprit or 'none'} ===")
        _p("=== APEX: final unit scores (weakest first) ===")
        for unit_id, info in unit_scores.items():
            _p(f"    {unit_id:>20} [{info['kind']}] failure={info['failure']:+.3f} "
               f"net={info['net']:+.3f} probed={info['n_probed']}/{info['n_assertions']}")

    return APEXOutput(
        rubric_tree=tree,
        mappings=mappings,
        rounds=rounds,
        total_exams_run=total_exams,
        workflow_summary=workflow.to_summary(),
        unit_scores=unit_scores,
    )


def _print_tree_status(tree: RubricTree, round_number: int, verbose: bool = True) -> None:
    if not verbose:
        return
    leaves = tree.all_leaves()
    unresolved = tree.unresolved_leaves()
    avg_u = avg_uncertainty(leaves)
    avg_u_unresolved = avg_uncertainty(unresolved) if unresolved else 0.0
    print(
        f"  Tree: {len(leaves)} leaves total, {len(unresolved)} unresolved "
        f"after round {round_number}"
    )
    print(
        f"  Avg uncertainty — all leaves: {avg_u:.4f} | "
        f"unresolved only: {avg_u_unresolved:.4f}"
    )
    top = sorted(leaves, key=lambda n: n.uncertainty, reverse=True)[:6]
    for node in top:
        tag = "UNRESOLVED" if not node.is_resolved else f"RESOLVED:{'holds' if node.confidence >= 0.5 else 'fails'}"
        print(
            f"    [{tag}] u={node.uncertainty:.3f} conf={node.confidence:.3f} "
            f"id={node.id} | {node.assertion[:65]}..."
        )


def _build_mappings(tree: RubricTree) -> list[AssertionMapping]:
    """Assertion -> unit mapping, weakest first by HEALTH (polarity-aware)."""
    leaves = tree.all_leaves()
    mappings = [
        AssertionMapping(
            assertion_id=leaf.id,
            assertion_text=leaf.assertion,
            # Attribution is structural: the unit the assertion was created under.
            associated_components=[leaf.unit] if leaf.unit else [],
            final_confidence=leaf.confidence,
        )
        for leaf in leaves
    ]
    health = {l.id: l.health for l in leaves}
    return sorted(mappings, key=lambda m: health.get(m.assertion_id, m.final_confidence))
