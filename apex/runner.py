from langchain_openai import ChatOpenAI

from apex.models import APEXOutput, APEXRound, AssertionMapping, RubricTree, WorkflowDefinition
from apex.nodes.node1_initialization import run_node1
from apex.nodes.node2_expansion import run_node2
from apex.nodes.node3_exam_generation import run_node3
from apex.nodes.node4_evaluator import run_node4
from apex.tools.ranking import avg_uncertainty

MAX_ROUNDS = 2


def run_apex(
    workflow: WorkflowDefinition,
    examiner_llm: ChatOpenAI,
    workflow_llm: ChatOpenAI,
) -> APEXOutput:
    print("\n=== APEX Node 1: Initializing rubric tree ===")
    tree = run_node1(workflow, examiner_llm)
    _print_tree_status(tree, round_number=0)

    rounds: list[APEXRound] = []
    total_exams = 0
    all_previous_questions: list = []

    for round_num in range(1, MAX_ROUNDS + 1):
        print(f"\n=== APEX Node 2: Round {round_num} — expansion check ===")
        budget_exhausted = round_num == MAX_ROUNDS
        tree, should_stop = run_node2(tree, workflow, budget_exhausted, examiner_llm)

        if should_stop:
            print("  → Stopping condition met (budget or all leaves resolved).")
            break

        print(f"\n=== APEX Node 3: Round {round_num} — exam generation ===")
        exams = run_node3(tree, workflow, round_num, examiner_llm, previous_questions=all_previous_questions)
        if not exams:
            print("  → No exams generated. Stopping.")
            break

        print(f"  → {len(exams)} exam(s) generated:")
        for eq in exams:
            print(f"     [{eq.id}] {eq.task_description[:90]}...")

        print(f"\n=== APEX Node 4: Round {round_num} — evaluation ===")
        apex_round = run_node4(exams, tree, round_num, examiner_llm, workflow_llm, workflow)
        rounds.append(apex_round)
        total_exams += len(exams)
        all_previous_questions.extend(exams)

        _print_tree_status(tree, round_num)

        if not tree.unresolved_leaves():
            print("  → All leaves resolved. Stopping.")
            break

    mappings = _build_mappings(tree)
    return APEXOutput(
        rubric_tree=tree,
        mappings=mappings,
        rounds=rounds,
        total_exams_run=total_exams,
        workflow_summary=workflow.to_summary(),
    )


def _print_tree_status(tree: RubricTree, round_number: int) -> None:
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
        tag = "UNRESOLVED" if not node.is_resolved else "resolved "
        print(
            f"    [{tag}] u={node.uncertainty:.3f} conf={node.confidence:.3f} "
            f"id={node.id} | {node.assertion[:65]}..."
        )


def _build_mappings(tree: RubricTree) -> list[AssertionMapping]:
    mappings = [
        AssertionMapping(
            assertion_id=leaf.id,
            assertion_text=leaf.assertion,
            associated_components=leaf.components,
            final_confidence=leaf.confidence,
        )
        for leaf in tree.all_leaves()
    ]
    return sorted(mappings, key=lambda m: m.final_confidence)
