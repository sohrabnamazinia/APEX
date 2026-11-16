"""DCFA (Wang et al., EMNLP 2026) on AXEBench, run with its authors' code.

`DCFA_failure_attribution.py` and its prompts are used unchanged from a checkout of the
authors' repository (`--repo`, the directory that holds that file). This driver feeds it the
logs exported by export_whowhen.py, one log per call, and collects the agent it names:

  * each log is passed with its question and history only, so the method never sees a label;
  * the main model and the candidate-scoring model are both `gpt-5-mini` on the OpenAI API,
    and `temperature` is not sent, since that model accepts only its default;
  * `torch`, `transformers` and `numpy` are imported by the method file for a local-model path
    that is not used here, so they are stubbed when they are not installed;
  * finished logs are cached under `--work`, so an interrupted run resumes.

The logs carry no reference answer, so the part of DCFA that scores candidates against one
does not apply.

Usage:
    python -m experiments.export_whowhen --bench data/axebench.json --split main \\
        --out outputs/external/whowhen_main
    python -m experiments.dcfa_baseline --repo <DCFA checkout>/Automated_FA \\
        --logs outputs/external/whowhen_main --name main --work outputs/external/dcfa_runs \\
        --out outputs/experiments/dcfa_main.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "gpt-5-mini"


def _stub(name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def __getattr__(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)

        def unavailable(*args, **kwargs):
            raise RuntimeError(f"{name}.{attr} is not available")
        return unavailable
    module.__getattr__ = __getattr__
    return module


def load_dcfa(repo: str):
    """Import the authors' method file and route its API client through `client_factory`."""
    from dotenv import load_dotenv
    load_dotenv()
    sys.path.insert(0, repo)
    stubbed = []
    for name in ("torch", "transformers", "numpy"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = _stub(name)
            stubbed.append(name)
            if name == "torch":
                nn, fn = _stub("torch.nn"), _stub("torch.nn.functional")
                nn.functional = fn
                sys.modules["torch"].nn = nn
                sys.modules["torch.nn"], sys.modules["torch.nn.functional"] = nn, fn
    import openai
    import DCFA_failure_attribution as dcfa
    if "numpy" in stubbed:               # the OpenAI SDK must not find the stub
        sys.modules.pop("numpy", None)
    dcfa.KNOWN_GPT_MODELS.add(MODEL)
    return dcfa, openai


def main(repo: str, logs_dir: str, name: str, work: str, workers: int, out_path: str) -> None:
    dcfa, openai = load_dcfa(repo)
    lock, local, usage = threading.Lock(), threading.local(), {}

    def meter(key: str) -> dict:
        return usage.setdefault(key, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})

    real_client = openai.OpenAI

    def client_factory(api_key=None, base_url=None, **kwargs):
        client = real_client(api_key=api_key, base_url=base_url, max_retries=8, timeout=600)
        create = client.chat.completions.create

        def chat(**kw):
            kw.pop("temperature", None)
            r = create(**kw)
            with lock:
                u = meter(local.key)
                u["calls"] += 1
                if r.usage:
                    u["prompt_tokens"] += r.usage.prompt_tokens
                    u["completion_tokens"] += r.usage.completion_tokens
            return r
        client.chat.completions.create = chat
        return client

    dcfa.OpenAI = client_factory
    index = json.load(open(os.path.join(logs_dir, "index.json")))
    for sub in ("inputs", "results"):
        os.makedirs(os.path.join(work, sub), exist_ok=True)
    os.makedirs(os.path.join(repo, "outputs"), exist_ok=True)

    def one(entry: dict) -> dict:
        n = entry["file"][:-5]
        key = f"{name}_{n}"
        local.key = key
        result_path = os.path.join(work, "results", key + ".json")
        if os.path.exists(result_path):
            return json.load(open(result_path))
        log = json.load(open(os.path.join(logs_dir, entry["file"])))
        agents = [a["id"] for a in log.get("agents", [])]
        in_dir = os.path.join(work, "inputs", key)
        os.makedirs(in_dir, exist_ok=True)
        json.dump({"question": log["question"], "ground_truth": log["ground_truth"],
                   "history": log["history"]}, open(os.path.join(in_dir, entry["file"]), "w"))
        args = argparse.Namespace(
            input_dir=in_dir, output=os.path.join(repo, "outputs/attribution_result.json"),
            model=MODEL, api_key=os.environ["OPENAI_API_KEY"], base_url=None, LCCE=MODEL,
            local_llm_type="vllm", vllm_api_key=os.environ["OPENAI_API_KEY"], vllm_base_url=None,
            local_model_path=None, device="cpu", k=dcfa.DEFAULT_K, max_iterations=5,
            max_retries=3)
        error = None
        try:
            dcfa.main(args)
        except Exception as e:                           # noqa: BLE001
            error = f"{type(e).__name__}: {str(e)[:200]}"
        report = os.path.join(repo, f"outputs/DCFA_{MODEL}_{key}.txt")
        text = open(report).read() if os.path.exists(report) else ""
        named = re.findall(r"Agent Name: (.*?)\s*\n", text)
        agent = named[-1].strip() if named else None
        with lock:
            spent = dict(meter(key))
        row = {"id": entry["id"], "unit": entry["unit"], "unit_kind": entry["unit_kind"],
               "pred_agent": agent if agent in agents else None, "error": error, "usage": spent}
        if agent is not None or error is None:
            json.dump(row, open(result_path, "w"), indent=1)
        return row

    results = []
    with ThreadPoolExecutor(workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(one, e) for e in index]), 1):
            results.append(fut.result())
            print(f"  [{n}/{len(index)}] {results[-1]['id']} -> {results[-1]['pred_agent']}",
                  flush=True)
    order = {e["id"]: n for n, e in enumerate(index)}
    results.sort(key=lambda r: order[r["id"]])
    total = {k: sum(r.get("usage", {}).get(k, 0) for r in results)
             for k in ("prompt_tokens", "completion_tokens", "calls")}
    json.dump({"method": "dcfa", "model": MODEL, "usage": {MODEL: total}, "results": results},
              open(out_path, "w"), indent=1)
    agents = [r for r in results if r["unit_kind"] == "agent"]
    print(f"dcfa: {sum(r['pred_agent'] == r['unit'] for r in results)}/{len(results)} top-1, "
          f"{sum(r['pred_agent'] == r['unit'] for r in agents)}/{len(agents)} on agents"
          f"  -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="directory holding DCFA_failure_attribution.py")
    ap.add_argument("--logs", required=True, help="directory written by export_whowhen.py")
    ap.add_argument("--name", required=True, help="label of this set of logs, used in file names")
    ap.add_argument("--work", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(os.path.abspath(a.repo), a.logs, a.name, a.work, a.workers, a.out)
