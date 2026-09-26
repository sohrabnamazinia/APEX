"""Central LLM factory.

APEX examiner/judge    ->  gpt-5-mini   (stronger: examines the workflow)
Target workflow agents ->  gpt-4o-mini  (weaker: the system being examined)

The examiner must be the stronger model: it writes the rubric, decides what to probe next
and judges assertions. Keeping the examined workflow on a cheaper model also keeps the two
roles clearly separate in the results.
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

load_dotenv()

# Fail fast on dead connections instead of hanging forever. Without a timeout, a request
# in flight when the machine sleeps (or the network drops) leaves a half-open socket and
# the calling thread blocks indefinitely. With these settings a stalled call errors out
# after REQUEST_TIMEOUT seconds and is retried up to MAX_RETRIES times.
REQUEST_TIMEOUT = 180
MAX_RETRIES = 4


class UsageMeter(BaseCallbackHandler):
    """Counts calls and tokens per model, so examination cost can be reported.

    Thread-safe: the harness runs many diagnoses concurrently.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: dict = defaultdict(int)
        self.prompt_tokens: dict = defaultdict(int)
        self.completion_tokens: dict = defaultdict(int)

    def on_llm_end(self, response, **kwargs) -> None:  # noqa: ANN001
        out = getattr(response, "llm_output", None) or {}
        model = out.get("model_name", "unknown")
        usage = out.get("token_usage", {}) or {}
        with self._lock:
            self.calls[model] += 1
            self.prompt_tokens[model] += int(usage.get("prompt_tokens", 0))
            self.completion_tokens[model] += int(usage.get("completion_tokens", 0))

    def snapshot(self) -> dict:
        with self._lock:
            return {m: {"calls": self.calls[m],
                        "prompt_tokens": self.prompt_tokens[m],
                        "completion_tokens": self.completion_tokens[m],
                        "total_tokens": self.prompt_tokens[m] + self.completion_tokens[m]}
                    for m in set(self.calls) | set(self.prompt_tokens)}

    def reset(self) -> None:
        with self._lock:
            self.calls.clear(); self.prompt_tokens.clear(); self.completion_tokens.clear()


# One process-wide meter; pass `meter=None` to opt a model out of accounting.
METER = UsageMeter()


def get_examiner_llm() -> ChatOpenAI:
    extra = {}
    if os.environ.get("APEX_REASONING_EFFORT"):
        extra["reasoning_effort"] = os.environ["APEX_REASONING_EFFORT"]
    return ChatOpenAI(
        model=os.environ.get("APEX_EXAMINER_MODEL", "gpt-5-mini"),
        api_key=os.environ["OPENAI_API_KEY"],
        **extra,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
        callbacks=[METER],
    )


def get_workflow_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ.get("APEX_WORKFLOW_MODEL", "gpt-4o-mini"),
        temperature=0,
        api_key=os.environ["OPENAI_API_KEY"],
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
        callbacks=[METER],
    )
