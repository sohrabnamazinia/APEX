# APEX
**Adaptive Progressive Examination of LLM-based Multi-Agent Workflows**

APEX is a research framework for systematically evaluating LLM-based agentic workflows. Unlike static one-shot evaluation, APEX adaptively generates targeted exam questions over multiple rounds, progressively resolving uncertainty about where a workflow fails and which component is responsible.

---

## How it works

APEX models a workflow as W = (G, T, C) — a graph of agents, a task specification, and an execution context. It maintains a hierarchical rubric tree R of assertions about workflow behaviour, and updates beliefs over those assertions via targeted examination rounds.

Each round:
1. **Node 2 — Expansion**: broad uncertain leaf assertions are decomposed into more specific children
2. **Node 3 — Exam Generation**: targeted coding questions are generated for the most uncertain assertions, selected via MMR + RDUG
3. **Node 4 — Evaluation**: questions are run through the target workflow, the examiner judges the trajectory, and beliefs are updated via EMA

After all rounds, APEX outputs a ranked list of the weakest assertions and the workflow components responsible.

---

## Project structure

```
apex/
  models.py                   — core dataclasses (RubricNode, RubricTree, ExamQuestion, APEXRound, ...)
  runner.py                   — main APEX loop (orchestrates nodes 1–4)
  llm.py                      — LLM factory (examiner: gpt-4o, workflow: gpt-4o-mini)
  nodes/
    node1_initialization.py   — build initial rubric tree from workflow definition
    node2_expansion.py        — expand broad uncertain leaf assertions
    node3_exam_generation.py  — generate and select targeted exam questions
    node4_evaluator.py        — execute workflow, judge trajectory, update beliefs
  tools/
    ranking.py                — rank_by_uncertainty, mmr_select, rdug, avg_uncertainty
    belief_update.py          — apply_ema_update (EMA belief revision)

static_eval/
  evaluator.py                — one-shot fixed-rubric baseline for comparison

target_workflow/
  agents.py                   — Planner, Coder, Verifier agent implementations
  executor.py                 — execute_workflow tool (runs the 3-agent pipeline)

inputs/
  coding_workflow.json        — workflow definition (graph, task, context)

outputs/
  run_YYYYMMDD_HHMMSS/        — timestamped results per run
    apex_rubric_tree.json
    apex_mappings.json
    apex_rounds.json
    static_result.json
    comparison.json

experiment.py                 — top-level entry point
```

---

## Key design choices

| Component | Design |
|---|---|
| Uncertainty | Binary entropy H(p) — peaks at 1.0 when conf=0.5 |
| Resolution criterion | H < 0.97 — equivalent to conf ≥ 0.62 or ≤ 0.38 |
| Belief update | EMA: conf ← (1−α)·conf + α·score, α=0.7 |
| Question scoring | RDUG: Σ u(aᵢ)·γ^(i−1), γ=0.5 |
| Question selection | MMR: λ·RDUG − (1−λ)·max Jaccard, λ=0.8 |
| Examiner LLM | gpt-4o (evaluates the workflow) |
| Workflow LLM | gpt-4o-mini (the system being evaluated) |
| Max rounds | 5 |
| Pool size | 4 candidate questions per round |
| Selected per round | TOP_K = 1 |

---

## AXE — Agentic eXecution Engine

AXE is APEX's reference engine for the workflow model `W=(G,T,C,τ)`. It **compiles** a
plain-English description of a multi-agent workflow into a typed, editable workflow, and
**executes** it on any task, producing the trajectory APEX examines. Core rule: one node =
one LLM-based decision unit; one activation = one LLM call.

```
English  →  axe.compile  →  W  →  axe.execute(W, task)  →  τ
```

### Interactive session (CLI)

From the repo root, start a persistent session that holds one workflow in memory:

```bash
python -m axe
```

Inside the session:

- `help` — list all commands
- `help <command>` — show that command's **description and an example**

Typical flow: `compile …` (or `load <spec.json>`) → `show` → `execute <task>`.

| command | purpose |
|---|---|
| `compile <english>` | build a workflow from a description |
| `load <path.json>` | load an existing workflow spec (no API cost) |
| `show` | print units, edges, topology, metadata |
| `execute <task>` | run the workflow on a task |
| `prompt <id> :: <text>` | customize a unit's system prompt |
| `validate <check>` | grade the workflow against a natural-language property |
| `tools` / `verbose` / `quit` | set tools / toggle logs / exit |

### From Python

```python
import axe
from apex.llm import get_examiner_llm, get_workflow_llm

wf = axe.compile(
    "A planner plans, a coder writes Python, a reviewer checks bugs and edge cases.",
    tools=["create_code"], llm=get_examiner_llm(),
)
traj = axe.execute(wf, "Implement is_prime(n).", get_workflow_llm())
```

Both paths print human-readable progress logs (silence with `axe.set_verbose(False)`), and
both require `OPENAI_API_KEY` in `.env`. For experiments, create a controlled **variant**
with `axe.variant(wf, "verifier", system_prompt="…")` — it clones the workflow and applies
the change, leaving the baseline untouched.

---

## Setup

1. Clone the repo and install dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the root with your OpenAI key:

```
OPENAI_API_KEY=sk-...
```

3. Run the experiment:

```bash
python experiment.py
```

Results are saved to `outputs/run_YYYYMMDD_HHMMSS/`.

---

## Output files

| File | Contents |
|---|---|
| `apex_rubric_tree.json` | Full rubric tree after all rounds — confidence, entropy, components per node |
| `apex_mappings.json` | Assertion → component map sorted by confidence ascending (weakest first) |
| `apex_rounds.json` | Per-round trace — exam questions, agent trajectories, assertion scores |
| `static_result.json` | One-shot baseline scores for all leaf assertions |
| `comparison.json` | Side-by-side APEX vs. static summary |

---

## Workflow under evaluation

The default target is a **Planner → Coder → Verifier** coding workflow where the verifier has a deliberately planted weakness — it checks only syntax and structure, not semantic correctness or edge cases. APEX is designed to localise this weakness through adaptive probing.

To evaluate a different workflow, replace `inputs/coding_workflow.json` with your own workflow definition following the same schema (graph, task, context).
