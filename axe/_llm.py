"""Shared LLM helpers for AXE (single completion + JSON parsing)."""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


def complete(llm: Any, system: str, user: str) -> str:
    """One LLM turn. Accepts any ChatOpenAI-like object exposing `.invoke`."""
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content


def parse_json(raw: str) -> dict:
    """Parse a JSON object from an LLM response, tolerating ``` fences."""
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    return json.loads(raw)
