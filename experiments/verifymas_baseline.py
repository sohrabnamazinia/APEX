"""VerifyMAS (Qiao et al., NeurIPS 2026) on AXEBench, run with its authors' code.

The method's scripts and prompts are used unchanged from a checkout of the authors' repository
(`--repo`). This file only prepares their input, drives their zero-shot script on the OpenAI
API, and turns their output into the result format of this repository.

  convert  logs exported by export_whowhen.py -> the jsonl input of VerifyMAS, plus a key file
           with the labels, which the method never reads;
  run      their `zero_shot/inference_zeroshot_multi_agent_json_openai.py`, one log at a time,
           with a per-log cache so that an interrupted run resumes. The only change is to the
           API call: `temperature` is not sent, since `gpt-5-mini` accepts only its default;
  score    their per-log outputs (the cache of `run`, or the jsonl written by their
           `inference_zeroshot_multi_agent_json_eval_sft.py` with the fine-tuned verifier)
           -> a result file for summarize_main.py.

VerifyMAS returns a set of (agent, error type) pairs. The predicted agent is the one named in
the most pairs; a tie or an empty set gives no prediction.

Usage:
    python -m experiments.export_whowhen --bench data/axebench.json --split main \\
        --out outputs/external/whowhen_main
    python -m experiments.verifymas_baseline convert --logs outputs/external/whowhen_main \\
        --out outputs/external/verifymas_main.jsonl
    python -m experiments.verifymas_baseline run --repo <VerifyMAS checkout> \\
        --input outputs/external/verifymas_main.jsonl --cache outputs/external/verifymas_main
    python -m experiments.verifymas_baseline score --input outputs/external/verifymas_main.jsonl \\
        --cache outputs/external/verifymas_main --out outputs/experiments/verifymas_main.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT = "zero_shot/inference_zeroshot_multi_agent_json_openai.py"


def key_path(input_path: str) -> str:
    return input_path.replace(".jsonl", "_key.json")


def convert(logs_dir: str, out_path: str) -> None:
    rows, keys = [], []
    for e in json.load(open(os.path.join(logs_dir, "index.json"))):
        log = json.load(open(os.path.join(logs_dir, e["file"])))
        history = log["history"]
        if isinstance(history, str):
            history = ast.literal_eval(history)
        conversation = [{"step": n + 1, "agent_name": h["name"], "agent_role": h.get("role", ""),
                         "content": h["content"]} for n, h in enumerate(history)]
        rows.append({"id": e["id"],
                     "metadata": {"framework": "axe",
                                  "num_agents": len({c["agent_name"] for c in conversation})},
                     "input": {"query": log["question"], "conversation_history": conversation}})
        keys.append({"id": e["id"], "unit": e["unit"], "unit_kind": e["unit_kind"]})
    with open(out_path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(keys, open(key_path(out_path), "w"), indent=1)
    print(f"{len(rows)} logs -> {out_path}")


def run(repo: str, input_path: str, cache: str, model: str, workers: int) -> None:
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()
    spec = importlib.util.spec_from_file_location("verifymas", os.path.join(repo, SCRIPT))
    vm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vm)
    local = threading.local()

    def call(client, model, system_prompt, user_content, max_output_tokens, temperature):
        resp = client.responses.create(
            model=model, max_output_tokens=max_output_tokens,
            input=[{"role": "system", "content": system_prompt},
                   {"role": "user", "content": user_content}])
        local.usage["prompt_tokens"] += resp.usage.input_tokens
        local.usage["completion_tokens"] += resp.usage.output_tokens
        local.usage["calls"] += 1
        return vm._extract_response_text(resp)

    vm.call_openai_once = call
    samples = vm.read_jsonl(input_path)
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in samples if not os.path.exists(os.path.join(cache, f"{s['id']}.json"))]
    print(f"{len(samples)} logs, {len(todo)} to run", flush=True)
    client = OpenAI(max_retries=2, timeout=600)

    def one(sample: dict) -> None:
        local.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        result = vm.batch_infer_jsonl_zeroshot_joint_openai(
            samples=[sample], client=client, model=model, positive_labels={"entail"},
            max_output_tokens=8000, temperature=0.0, max_retries=5, retry_sleep=4.0,
            sleep_between_calls=0.0, save_every=0, tmp_output_jsonl=None)[0]
        result["usage"] = dict(local.usage)
        json.dump(result, open(os.path.join(cache, f"{sample['id']}.json"), "w"),
                  ensure_ascii=False)

    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(one, s): s["id"] for s in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:                       # noqa: BLE001
                print(f"  FAILED {futures[fut]}: {type(e).__name__}", flush=True)
            print(f"  [{n}/{len(todo)}]", flush=True)


def predicted_agent(failures: list):
    counts = collections.Counter(p["agent_name"] for p in failures).most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return None
    return counts[0][0]


def score(input_path: str, cache: str, predictions: str, model: str, out_path: str) -> None:
    rows, usage = {}, collections.Counter()
    if predictions:
        for line in open(predictions):
            if line.strip():
                r = json.loads(line)
                rows[r["trajectory_id"]] = r
    else:
        for name in os.listdir(cache):
            r = json.load(open(os.path.join(cache, name)))
            rows[r["trajectory_id"]] = r
            usage.update(r.get("usage", {}))
    results = []
    for k in json.load(open(key_path(input_path))):
        failures = rows[k["id"]]["predicted_failures"] if k["id"] in rows else []
        results.append({"id": k["id"], "unit": k["unit"], "unit_kind": k["unit_kind"],
                        "pred_agent": predicted_agent(failures),
                        "pred_agents_all": sorted({p["agent_name"] for p in failures})})
    json.dump({"method": "verifymas", "model": model, "usage": {model: dict(usage)},
               "results": results}, open(out_path, "w"), indent=1)
    agents = [r for r in results if r["unit_kind"] == "agent"]
    hits = sum(r["pred_agent"] == r["unit"] for r in results)
    print(f"verifymas: {hits}/{len(results)} top-1, "
          f"{sum(r['pred_agent'] == r['unit'] for r in agents)}/{len(agents)} on agents"
          f"  -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--logs", required=True, help="directory written by export_whowhen.py")
    c.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", required=True, help="checkout of the authors' repository")
    r.add_argument("--input", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--model", default="gpt-5-mini")
    r.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("score")
    s.add_argument("--input", required=True)
    s.add_argument("--cache", default="")
    s.add_argument("--predictions", default="",
                   help="jsonl written by the authors' script for their fine-tuned verifier")
    s.add_argument("--model", default="gpt-5-mini")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.stage == "convert":
        convert(a.logs, a.out)
    elif a.stage == "run":
        run(a.repo, a.input, a.cache, a.model, a.workers)
    else:
        score(a.input, a.cache, a.predictions, a.model, a.out)
