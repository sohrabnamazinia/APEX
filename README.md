<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="APEX" width="320">
  </picture>
</p>

<h1 align="center">Adaptive Progressive Examination of Agentic Workflows</h1>

![APEX in 60 seconds](assets/apex-teaser.gif)

APEX localizes weaknesses in LLM-based agentic workflows at the level of their units (agents,
channels, shared memory and tools) and identifies the aspect in which each weak unit is weak. It
does so before a failure occurs, by examining the workflow instead of reading a failed trajectory:
it builds a rubric tree of per-unit assertions from the workflow specification, runs the probes
whose verdicts would most reduce its uncertainty about those assertions, and returns the weak units,
ranked, each with the assertions it fails.

This repository contains APEX, the AXE execution engine, the AXEBench benchmark, the baselines, and
the scripts behind every experiment.

## Repository layout

```
apex/                  the examiner
  nodes/node1_*.py       rubric tree construction from the workflow specification
  nodes/node2_*.py       node expansion (resolve, expand or keep each open assertion)
  nodes/node3_*.py       probe selection (RDUG scoring and MMR selection)
  nodes/node4_*.py       probe execution through AXE, judging and belief update
  tools/ranking.py       RDUG and MMR
  select.py              localizer (APEX) and the score-only variant (APEX-rule)
  repair.py              repair of a workflow from a diagnosis
  models.py              workflow, rubric tree and Beta belief state
  llm.py                 model configuration and token accounting
axe/                   execution engine: compilation, execution with per-turn footprints,
                       and unit-level perturbation (agents, tools, channels, memory)
baselines/whowhen.py   all-at-once, step-by-step and binary-search failure attribution
baselines/dover.py     DoVer-style attribution: hypothesize, intervene and re-execute, on AXE
marble/                the coding workflow (three agents), its topology variants, and the
                       100 coding tasks it is run on
target_workflow/       the Exec(W, probe) interface APEX uses to run a workflow through AXE
experiments/           benchmark generation, evaluation, repair, robustness, validation, summaries
data/                  AXEBench, and the tasks, workflow and perturbations of the second coding
                       workflow (data/humaneval/) and of the question-answering workflow
                       (data/hotpotqa/)
```

In the code, a channel between two agents is a unit of kind `edge` (for example
`agent1<->agent2`).

## Setup

Python 3.9 or later.

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=<your key>" > .env
```

APEX (examiner, judge, localizer) and the baselines run on `gpt-5-mini`; the examined workflow runs
on `gpt-4o-mini`. Both can be changed with `APEX_EXAMINER_MODEL` and `APEX_WORKFLOW_MODEL`.

## AXEBench

| file | contents |
|---|---|
| `data/axebench.json` | 1,200 instances: 100 coding tasks, each with 12 perturbations (500 agents, 300 channels, 200 tools, 200 memory) |
| `data/axebench_severity.json` | 67 agent and memory instances at the faint, subtle and moderate severity levels |
| `data/splits.json` | instance ids of the main evaluation subset (165), the ablation subset (45), the HumanEval evaluation subset (80) and the HotpotQA evaluation subset (84) |
| `data/axebench_mesh_humaneval.json` | 1,968 instances: the same three-agent workflow on the 164 HumanEval problems |
| `data/humaneval/axebench_humaneval.json` | 1,964 instances: a second, four-agent chain workflow on the 164 HumanEval problems |
| `data/axebench_chain_marble.json` | 1,200 instances: the four-agent chain workflow on the 100 coding tasks |
| `data/hotpotqa/axebench_hotpotqa.json` | 142 instances: a four-agent question-answering workflow on 12 HotpotQA questions |

The coding part of AXEBench crosses two workflows with two task sources, 6,332 instances in total;
the question-answering part extends it beyond coding.

Each instance carries the full workflow specification, the task, the perturbation that was applied
(`perturbation`), the perturbed unit (`unit`, the label), a plain statement of the weakened aspect
(`aspect`), and the perturbed trajectory. `healthy_trajectory_ref` points into the file's
`healthy_runs`, the unperturbed run of the same task. An instance is kept only if the perturbation
changed the recorded behavior of the run.

The HumanEval split uses a second workflow, a four-agent chain (planner, developer, tester,
maintainer) that AXE compiled from `data/humaneval/description.txt`, with its own perturbations
(`data/humaneval/faults.json`) and the HumanEval problems as tasks (`data/humaneval/tasks.jsonl`).
Any experiment runs on it by setting

```bash
export APEX_WORKFLOW_PATH=data/humaneval/workflow.json
export APEX_TASKS_PATH=data/humaneval/tasks.jsonl
export APEX_FAULTS_PATH=data/humaneval/faults.json
```

The question-answering workflow is a four-agent chain (retriever, reasoner, verifier, answerer)
compiled from `data/hotpotqa/description.txt`, with the tools `record_evidence` and `submit_answer`
and its own perturbations (`data/hotpotqa/faults.json`). Its agents are perturbed by replacing part
of what they state with placeholders (`blank_statements`) instead of emptying function bodies. The
tasks are built from the HotpotQA distractor dev set:

```bash
python -m experiments.prepare_hotpotqa --parquet <hotpot_dev_distractor.parquet> \
    --out data/hotpotqa/tasks.jsonl
export APEX_WORKFLOW_PATH=data/hotpotqa/workflow.json
export APEX_TASKS_PATH=data/hotpotqa/tasks.jsonl
export APEX_FAULTS_PATH=data/hotpotqa/faults.json
```

To regenerate the benchmark:

```bash
python -m experiments.generate_axebench --tasks 100 --units agent tool edge memory \
    --severities severe --task-seed 7 --out data/axebench.json
```

## Reproducing the experiments

Results are written to `outputs/`, which is not tracked.

**Localization accuracy.** APEX, APEX-rule, the three Who&When baselines and random on the main
subset:

```bash
python -m experiments.eval_axebench --bench data/axebench.json --split main \
    --out outputs/experiments/main.json
python -m experiments.reselect outputs/experiments/main.json      # -> main_final.json
python -m experiments.summarize_main main=outputs/experiments/main_final.json
```

`reselect.py` applies the final localizer to the saved diagnoses without re-executing anything;
every reported APEX number is scored this way. The HumanEval and HotpotQA results use the same
commands with the environment variables above, the corresponding benchmark file, and
`--split humaneval` or `--split hotpotqa`.

**Execution-matched baselines.** APEX-random is `APEX_ABLATION=random` with `--methods apex`: it
selects probes at random but keeps APEX's own rubric, judge, localizer and probe budget.
All-at-once x10 is `multirun_baseline.py`, which gives all-at-once ten executions of the
perturbed workflow instead of one:

```bash
python -m experiments.multirun_baseline --bench data/axebench.json --split main --runs 10 \
    --out outputs/experiments/main_aao10.json
```

**Any-unit all-at-once.** The all-at-once baseline given ten executions, the workflow
specification and the unit guidance of APEX's localizer, and free to name any unit. The executions
are stored once and read by every variant; `trace_guided` reads the agents' messages and tool calls
with the guidance, and `trace` is the same without the guidance:

```bash
python -m experiments.anyunit_baseline execute --bench data/axebench.json --split main \
    --out outputs/experiments/anyunit_main_exec.jsonl
python -m experiments.anyunit_baseline attribute --bench data/axebench.json --split main \
    --exec outputs/experiments/anyunit_main_exec.jsonl --variant trace_guided \
    --out outputs/experiments/anyunit_main.json
```

**VerifyMAS and DCFA.** Both are run with their authors' code and prompts, unchanged, on logs that
`export_whowhen.py` writes in the Who&When format. The drivers take the path of a checkout of the
authors' repository and write a result file that `summarize_main.py` reads:

```bash
python -m experiments.export_whowhen --bench data/axebench.json --split main \
    --out outputs/external/whowhen_main
python -m experiments.verifymas_baseline convert --logs outputs/external/whowhen_main \
    --out outputs/external/verifymas_main.jsonl
python -m experiments.verifymas_baseline run --repo <VerifyMAS> \
    --input outputs/external/verifymas_main.jsonl --cache outputs/external/verifymas_main
python -m experiments.verifymas_baseline score --input outputs/external/verifymas_main.jsonl \
    --cache outputs/external/verifymas_main --out outputs/experiments/verifymas_main.json
python -m experiments.dcfa_baseline --repo <DCFA>/Automated_FA \
    --logs outputs/external/whowhen_main --name main --work outputs/external/dcfa_runs \
    --out outputs/experiments/dcfa_main.json
```

VerifyMAS-7B is the same `score` step over the output of the authors' script for their fine-tuned
verifier (`--predictions <file>.jsonl` in place of `--cache`).

**DoVer-style.** A re-implementation of DoVer's hypothesize, intervene and re-execute loop on AXE:

```bash
python -m experiments.dover_baseline --bench data/axebench.json --split main \
    --out outputs/experiments/dover_main.json
```

**Aspects.** `rescore_aspects.py` recomputes the aspect evaluation of a finished run without
changing its predictions.

**Severity.** The same evaluation on the severity instances, restricted to APEX and the baselines:

```bash
python -m experiments.eval_axebench --bench data/axebench_severity.json \
    --methods apex all_at_once step_by_step binary_search --out outputs/experiments/severity.json
```

**Ablations.** Set `APEX_ABLATION` to `single_round`, `flat` or `random` and evaluate APEX on the
ablation subset:

```bash
APEX_ABLATION=flat python -m experiments.eval_axebench --bench data/axebench.json \
    --split ablation --methods apex --out outputs/experiments/abl_flat.json
python -m experiments.reselect outputs/experiments/abl_flat.json
python -m experiments.summarize_ablation full=outputs/experiments/main_final.json \
    flat=outputs/experiments/abl_flat_final.json single_round=... random=...
```

**Localizer prompt.** `APEX_ABLATION=localizer_no_rules` removes the list of symptoms from the
localizer's prompt and `APEX_ABLATION=localizer_plain` removes all guidance on unit kinds. Both are
applied to the saved diagnoses of a finished run with `reselect.py`:

```bash
APEX_ABLATION=localizer_plain python -m experiments.reselect outputs/experiments/main.json \
    --out outputs/experiments/main_localizer_plain.json
```

**Uncertainty.** `APEX_ABLATION=mean_entropy` replaces the uncertainty of an assertion by the
entropy of its posterior mean; it is evaluated like the other ablations.

**Cost.** `APEX_TOP_K` sets the number of probes selected per round (B) and `APEX_MAX_ROUNDS` caps
the number of rounds; token usage is recorded in every output file.

**Repair.** Each instance is run healthy, perturbed, repaired from APEX's diagnosis, and repaired
without it, and every final solution is scored by the same grader:

```bash
python -m experiments.eval_repair --eval outputs/experiments/main.json \
    --bench data/axebench.json --per-kind 12 --out outputs/experiments/repair.json
```

**Robustness.** `robustness.py` generates instances for one topology variant of the workflow
(`chain`, `star` or `mesh`); each is then evaluated and summarized like the main results. Setting
`APEX_EXAMINER_MODEL=gpt-4o-mini` repeats an arm with a different examiner:

```bash
python -m experiments.robustness --arm chain --tasks 3 17 --out outputs/axebench/rob_chain.json
APEX_WORKFLOW_PATH=marble/coding_workflow_chain.json python -m experiments.eval_axebench \
    --bench outputs/axebench/rob_chain.json --out outputs/experiments/rob_chain.json
python -m experiments.summarize_robustness chain=outputs/experiments/rob_chain_final.json ...
```

**Unperturbed workflows.** `eval_healthy.py` examines the workflow with nothing perturbed, against
the rubric of a perturbed run (`APEX_RUBRIC_CACHE`, which `eval_axebench.py` writes when the variable
is set). `abstain.py` then measures how well the failure scores separate unperturbed from perturbed
examinations (AUROC) and how often APEX names no unit, either with a threshold on the failure score
chosen on a quarter of the examinations (`--threshold`) or with a localizer prompt that allows an
empty answer (`--closing`):

```bash
APEX_RUBRIC_CACHE=outputs/experiments/rubric.pkl python -m experiments.eval_healthy --n 40 \
    --out outputs/experiments/healthy_main.json
python -m experiments.abstain --perturbed outputs/experiments/main_final.json \
    --healthy outputs/experiments/healthy_main.json --threshold --part test
```

`judge_dump.py --healthy N` records the judgments of such examinations, and
`judge_sheet.py build --fails 15 --holds 5` builds the blind sheet on which annotators check the
weaknesses APEX reports there.

**Validation.** `judge_dump.py` records every verdict of the assertion judge on a few instances;
`judge_sheet.py`, `bench_sheet.py` and `aspect_sheet.py` build blind labelling sheets for the
assertion judge, the benchmark labels and the aspect judge, with the answers withheld in a separate
key; `judge_multi.py` and `aspect_sheet.py score` compute Fleiss' kappa among annotators and the
agreement of the judge with their majority vote. Annotators' labels are not part of this
repository.

## Interactive use

`python -m experiments.compile_workflow --description <file> --tools ... --out <file>` compiles a
workflow from a natural-language description into a workflow file. `python -m axe` opens a shell that compiles a workflow from a natural-language description (asking
about structural choices it cannot settle alone), loads one from JSON, and executes it on tasks.
`python -m marble --run <task id>` runs the coding workflow on one of its tasks.

## Acknowledgements

The coding tasks and the three-agent coding workflow are taken from MultiAgentBench, the problems
of the second coding task source from HumanEval (Chen et al., 2021), and the questions of the
question-answering workflow from HotpotQA (Yang et al., 2018), distributed under CC BY-SA 4.0.
