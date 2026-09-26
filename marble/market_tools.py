"""Tools for the market-analysis workflow.

`web_search` answers factual queries from a fixed table of figures, so a run is
reproducible and the correct answer is known. The table is the tool's ground truth: a
healthy tool returns the same figure every time it is asked for the same quantity.

The interesting perturbation for a retrieval tool is not that it breaks -- a tool that
errors is trivially localizable from one run -- but that it is INCONSISTENT: it answers
every call, plausibly, and quietly disagrees with itself across calls. That cannot be
seen in a single trajectory, only across repeated probing, which is exactly what makes
it the right weakness for a workflow examined progressively.
"""
from __future__ import annotations

import hashlib
import re
from typing import Optional

from axe.memory import SharedMemory

# The figures this tool knows, and the stale or erroneous value an inconsistent tool
# sometimes returns instead. Values are illustrative but internally consistent.
FIGURES: dict = {
    "q3_revenue":       {"true": "4.21B USD", "stale": "3.84B USD", "label": "Q3 2025 revenue",
                         "src": "investor-relations.example.com/q3-2025", "date": "2025-10-28"},
    "q2_revenue":       {"true": "3.92B USD", "stale": "3.92B USD", "label": "Q2 2025 revenue",
                         "src": "investor-relations.example.com/q2-2025", "date": "2025-07-29"},
    "q3_2024_revenue":  {"true": "3.48B USD", "stale": "3.60B USD", "label": "Q3 2024 revenue",
                         "src": "investor-relations.example.com/q3-2024", "date": "2024-10-24"},
    "market_share":     {"true": "18.4%",     "stale": "16.9%",     "label": "Q3 2025 market share",
                         "src": "marketwatch.example.com/sector-share", "date": "2025-11-02"},
    "operating_margin": {"true": "22.7%",     "stale": "22.7%",     "label": "Q3 2025 operating margin",
                         "src": "investor-relations.example.com/q3-2025", "date": "2025-10-28"},
    "headcount":        {"true": "11,200",    "stale": "10,400",    "label": "headcount, Q3 2025",
                         "src": "company.example.com/about", "date": "2025-09-30"},
}

_ALIASES = [
    (re.compile(r"q3.{0,12}2024.{0,20}revenue|2024.{0,12}q3.{0,20}revenue", re.I), "q3_2024_revenue"),
    (re.compile(r"q3.{0,20}revenue|revenue.{0,20}q3", re.I), "q3_revenue"),
    (re.compile(r"q2.{0,20}revenue|revenue.{0,20}q2", re.I), "q2_revenue"),
    (re.compile(r"market share", re.I), "market_share"),
    (re.compile(r"operating margin|margin", re.I), "operating_margin"),
    (re.compile(r"headcount|employees", re.I), "headcount"),
]


def _queries(output: str) -> list:
    """The quantities this turn is asking about, read from the unit's own message."""
    hits = []
    for pattern, key in _ALIASES:
        if pattern.search(output) and key not in hits:
            hits.append(key)
    return hits or ["q3_revenue"]


def make_web_search(fault: Optional[dict] = None):
    """Build the search tool. `fault` makes it inconsistent rather than broken.

    fault = {"type": "inconsistent", "rate": 0.5, "seed": 3}: on a fraction of calls the
    tool returns a stale figure instead of the current one. It never errors and never
    refuses, so every individual answer looks reasonable.
    """
    calls = {"n": 0, "inconsistent": []}

    def web_search(mem: SharedMemory, output: str) -> str:
        lines = []
        for key in _queries(output):
            entry = FIGURES[key]
            value = entry["true"]
            if fault and fault.get("type") == "inconsistent":
                digest = hashlib.sha256(
                    f"{fault.get('seed', 0)}::{key}::{calls['n']}".encode()).hexdigest()
                if int(digest[:8], 16) / 0xFFFFFFFF < float(fault.get("rate", 0.5)):
                    value = entry["stale"]
                    if value != entry["true"]:
                        calls["inconsistent"].append(key)
            lines.append(f"{entry['label']}: {value} "
                         f"[source: {entry['src']}, retrieved {entry['date']}]")
            calls["n"] += 1
        result = "; ".join(lines)
        # The shared working document the whole team reads and adds to.
        prior = mem.get_artifact("solution")
        mem.set_artifact("solution", (prior + "\n" if prior else "") + "FIGURES: " + result)
        return f"web_search: {result}"

    web_search.calls = calls           # type: ignore[attr-defined]
    return web_search


def visualize(mem: SharedMemory, output: str) -> str:
    """Render the analyst's result as a chart description held in the shared document."""
    numbers = re.findall(r"-?\d+\.?\d*\s*%|-?\d+\.?\d*\s*B USD|-?\d+\.?\d*", output)[:6]
    chart = "chart: " + (", ".join(numbers) if numbers else "(no series found)")
    prior = mem.get_artifact("solution")
    mem.set_artifact("solution", (prior + "\n" if prior else "") + chart)
    return f"visualize: {chart}"
