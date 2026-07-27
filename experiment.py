import json
import os
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from apex.llm import get_examiner_llm, get_workflow_llm
from apex.models import (
    AgentNode,
    ExecutionContext,
    TaskSpec,
    WorkflowDefinition,
    WorkflowGraph,
)
from static_eval.llm_baseline import run_llm_baseline


def load_workflow(path: str) -> WorkflowDefinition:
    with open(path) as f:
        data = json.load(f)
    nodes = [AgentNode(**n) for n in data["graph"]["nodes"]]
    graph = WorkflowGraph(nodes=nodes, edges=data["graph"]["edges"])
    task = TaskSpec(**data["task"])
    context = ExecutionContext(**data["context"])
    return WorkflowDefinition(
        graph=graph,
        task=task,
        context=context,
        topology=data.get("topology", "chain"),
        max_iterations=data.get("max_iterations", 1),
    )


def save_outputs_apex(run_dir: str, apex_result, static_result: dict) -> None:
    """Kept for reference — not used in LLM baseline mode."""
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "apex_rubric_tree.json"), "w") as f:
        json.dump(apex_result.rubric_tree.to_dict(), f, indent=2)

    with open(os.path.join(run_dir, "apex_mappings.json"), "w") as f:
        mappings_data = [
            {
                "assertion_id": m.assertion_id,
                "assertion": m.assertion_text,
                "associated_components": m.associated_components,
                "final_confidence": round(m.final_confidence, 4),
            }
            for m in apex_result.mappings
        ]
        json.dump(mappings_data, f, indent=2)

    rounds_data = []
    for r in apex_result.rounds:
        questions = []
        for eq, traj in zip(r.exam_questions, r.trajectories):
            questions.append(
                {
                    "id": eq.id,
                    "task": eq.task_description,
                    "expected_behavior": eq.expected_behavior,
                    "target_assertions": eq.target_assertion_ids,
                    "trajectory": [
                        {
                            "agent": step.agent_id,
                            "type": step.step_type,
                            "output": step.content,
                        }
                        for step in traj.steps
                    ],
                }
            )
        rounds_data.append(
            {
                "round": r.round_number,
                "exam": {
                    "questions": questions,
                    "assertion_scores": {k: round(v, 4) for k, v in r.assertion_updates.items()},
                },
            }
        )
    with open(os.path.join(run_dir, "apex_rounds.json"), "w") as f:
        json.dump(rounds_data, f, indent=2)

    with open(os.path.join(run_dir, "static_result.json"), "w") as f:
        json.dump(static_result, f, indent=2)

    apex_leaves = apex_result.rubric_tree.all_leaves()
    comparison = {
        "apex": {
            "rounds_run": len(apex_result.rounds),
            "total_exams": apex_result.total_exams_run,
            "total_leaves": len(apex_leaves),
            "resolved_leaves": sum(1 for n in apex_leaves if n.is_resolved),
            "weakest_assertions": [
                {
                    "id": m.assertion_id,
                    "assertion": m.assertion_text,
                    "confidence": round(m.final_confidence, 4),
                    "components": m.associated_components,
                }
                for m in apex_result.mappings[:5]
            ],
        },
        "static": {
            "total_tasks_run": static_result["total_tasks_run"],
            "total_leaf_assertions": len(static_result.get("leaf_scores", {})),
            "weakest_assertions": sorted(
                [
                    {
                        "id": k,
                        "assertion": v["assertion"],
                        "confidence": round(v["score"], 4),
                        "components": v["components"],
                    }
                    for k, v in static_result.get("leaf_scores", {}).items()
                ],
                key=lambda x: x["confidence"],
            )[:5],
        },
    }
    with open(os.path.join(run_dir, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\nAll outputs saved → {run_dir}/")


def print_comparison_apex(apex_result, static_result: dict) -> None:
    """Kept for reference — not used in LLM baseline mode."""
    SEP = "=" * 65
    print(f"\n{SEP}")
    print("  RESULTS: APEX vs. STATIC EVALUATION")
    print(SEP)

    apex_leaves = apex_result.rubric_tree.all_leaves()
    resolved = sum(1 for n in apex_leaves if n.is_resolved)
    unresolved_leaves = [n for n in apex_leaves if not n.is_resolved]
    final_avg_u = avg_uncertainty(apex_leaves)
    final_avg_u_unresolved = avg_uncertainty(unresolved_leaves) if unresolved_leaves else 0.0

    print(f"\n{'─'*65}")
    print("  APEX (adaptive progressive examination)")
    print(f"{'─'*65}")
    print(f"  Rounds run              : {len(apex_result.rounds)}")
    print(f"  Total exams             : {apex_result.total_exams_run}")
    print(f"  Leaves resolved         : {resolved} / {len(apex_leaves)}")
    print(f"  Avg uncertainty (all)   : {final_avg_u:.4f}")
    print(f"  Avg uncertainty (unres.): {final_avg_u_unresolved:.4f}")
    print(f"\n  Weakest assertions (most likely failures):")
    for m in apex_result.mappings[:5]:
        comps = ", ".join(m.associated_components) if m.associated_components else "unknown"
        print(f"    conf={m.final_confidence:.3f}  component={comps}")
        print(f"    \"{m.assertion_text[:70]}\"")

    print(f"\n{'─'*65}")
    print("  STATIC EVAL (one-shot fixed rubric)")
    print(f"{'─'*65}")
    print(f"  Tasks run          : {static_result['total_tasks_run']}")
    print(f"  Assertions scored  : {len(static_result.get('leaf_scores', {}))}")
    static_sorted = sorted(
        static_result.get("leaf_scores", {}).items(),
        key=lambda x: x[1]["score"],
    )
    print(f"\n  Weakest assertions (lowest confidence):")
    for aid, info in static_sorted[:5]:
        comps = ", ".join(info.get("components", [])) or "unknown"
        print(f"    conf={info['score']:.3f}  component={comps}")
        print(f"    \"{info['assertion'][:70]}\"")

    print(f"\n{'─'*65}")
    print("  KEY DIFFERENCE")
    print(f"{'─'*65}")
    print("  APEX adaptively refines its rubric over multiple rounds,")
    print("  selecting the highest-uncertainty assertions each time and")
    print("  generating targeted probes — converging on WHERE the workflow")
    print("  fails and which component is responsible.")
    print()
    print("  Static eval runs once with a fixed rubric and aggregated")
    print("  trajectories — it may score assertions on average but has")
    print("  no mechanism to localize or progressively diagnose weaknesses.")
    print(SEP)


def main() -> None:
    workflow = load_workflow("inputs/coding_workflow.json")
    examiner_llm = get_examiner_llm()
    workflow_llm = get_workflow_llm()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("outputs", f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Single-Pass LLM Evaluation — Coding Workflow           ║")
    print("║  Examiner: gpt-4o   |   Target workflow: gpt-4o-mini   ║")
    print("╚══════════════════════════════════════════════════════════╝")

    result = run_llm_baseline(workflow, examiner_llm, workflow_llm, k=4)

    with open(os.path.join(run_dir, "single_pass_llm_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nAll outputs saved → {run_dir}/")
    print(f"\n{'─'*65}")
    print("  SINGLE-PASS LLM EVALUATION RESULTS")
    print(f"{'─'*65}")
    print(f"  Tasks run        : {result['total_tasks_run']}")
    print(f"  Assertions scored: {len(result['leaf_scores'])}")
    sorted_leaves = sorted(result["leaf_scores"].items(), key=lambda x: x[1]["score"])
    print(f"\n  Weakest assertions:")
    for aid, info in sorted_leaves[:5]:
        comps = ", ".join(info.get("components", [])) or "unknown"
        print(f"    conf={info['score']:.3f}  component={comps}")
        print(f"    \"{info['assertion'][:70]}\"")


if __name__ == "__main__":
    main()
