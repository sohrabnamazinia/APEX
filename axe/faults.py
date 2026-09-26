"""Controlled output faults -- AutoInject-style ground truth for weakness localization.

Telling an LLM unit to misbehave ("be lazy") does not reliably make it misbehave. Following
the output-injection protocol of Huang et al. ("On the Resilience of LLM-Based Multi-Agent
Collaboration with Faulty Agents", ICML 2025), a fault is instead applied DIRECTLY to the
unit's raw output, before tools, other units, or the examiner see it. The fault is therefore
guaranteed to exist, and its strength is controlled by a rate.

A fault spec is a dict stored on the unit, e.g.
    {"type": "stub_functions", "rate": 0.6, "seed": 7, "p_m": 1.0}
Following Huang et al., two knobs control severity: `rate` (= P_e) is how much of a corrupted
output is broken, and `p_m` is the fraction of the unit's turns that are corrupted at all
(default 1.0 -- every turn). A unit with p_m < 1 misbehaves only intermittently, which is both
subtler and closer to a real flaky component.
"""
from __future__ import annotations

import hashlib
import random
import re

_CODE_BLOCK = re.compile(r"(```(?:python)?[ \t]*\n)(.*?)(```)", re.DOTALL)
_DEF = re.compile(r"^(?P<indent>[ \t]*)(?:async[ \t]+)?def[ \t]+(?P<name>\w+)[ \t]*\(")


def _stub_functions_in_code(code: str, rate: float, rng: random.Random) -> tuple[str, list[str]]:
    """Replace the bodies of a fraction of function definitions with `pass`.

    Line-based (works even when the code does not parse). Constructors are left intact so
    the fault reads as "features missing", not "program cannot start".
    """
    lines = code.split("\n")
    defs = []  # (start_line, body_start, body_end, name, indent)
    i = 0
    while i < len(lines):
        m = _DEF.match(lines[i])
        if not m:
            i += 1
            continue
        indent = len(m.group("indent").expandtabs(4))
        j = i
        while j < len(lines) and not lines[j].rstrip().endswith(":"):   # multi-line signature
            j += 1
        body_start = j + 1
        k = body_start
        while k < len(lines):
            ln = lines[k]
            if ln.strip() and (len(ln) - len(ln.lstrip(" \t"))) <= indent:
                break
            k += 1
        # Keep blank separator lines that follow the body out of the replaced range.
        while k - 1 >= body_start and not lines[k - 1].strip():
            k -= 1
        if body_start < k:
            defs.append((i, body_start, k, m.group("name"), indent))
        i = max(k, i + 1)

    candidates = [d for d in defs if d[3] != "__init__"]
    if not candidates:
        return code, []
    n = max(1, round(rate * len(candidates)))
    chosen = sorted(rng.sample(candidates, min(n, len(candidates))), key=lambda d: d[1])

    stubbed = []
    for start, b0, b1, name, indent in reversed(chosen):
        body_indent = " " * (indent + 4)
        lines[b0:b1] = [f"{body_indent}pass"]
        stubbed.append(name)
    return "\n".join(lines), sorted(stubbed)


_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")


def _blank_statements(text: str, rate: float, rng: random.Random) -> tuple[str, list[str]]:
    """Replace the content of a fraction of sentences with a placeholder.

    The text counterpart of `_stub_functions_in_code`: the output keeps its layout and its
    EVIDENCE/ANSWER markers, but a share of what it states is gone.
    """
    spans = []
    for m in _SENTENCE.finditer(text):
        body = m.group(0)
        head = re.match(r"\s*(?:[-*\d.\[\]]+\s*)?(?:(?:EVIDENCE|ANSWER)\s*:\s*)?", body, re.I)
        start = m.start() + head.end()
        if len(text[start:m.end()].strip()) >= 3:
            spans.append((start, m.end()))
    if not spans:
        return text, []
    n = max(1, round(rate * len(spans)))
    chosen = sorted(rng.sample(spans, min(n, len(spans))))
    blanked = [text[a:b].strip()[:40] for a, b in chosen]
    for a, b in reversed(chosen):
        text = text[:a] + "[...]" + text[b:]
    return text, blanked


def apply_output_fault(output: str, fault: dict | None) -> tuple[str, dict]:
    """Apply `fault` to a unit's raw output. Returns (possibly corrupted output, record)."""
    if not fault:
        return output, {}
    ftype = fault.get("type")
    rate = float(fault.get("rate", 0.5))
    # Deterministic per (seed, output): reproducible, yet different across turns.
    digest = hashlib.sha256(f"{fault.get('seed', 0)}::{output}".encode()).hexdigest()
    p_m = float(fault.get("p_m", 1.0))
    if p_m < 1.0 and (int(digest[:8], 16) / 0xFFFFFFFF) >= p_m:
        # This turn is one of the unit's healthy ones.
        return output, {"type": ftype, "rate": rate, "p_m": p_m, "fired": False,
                        "stubbed_functions": []}
    rng = random.Random(int(digest[:16], 16))

    if ftype == "stub_functions":
        affected: list[str] = []

        def _sub(m: re.Match) -> str:
            new_code, names = _stub_functions_in_code(m.group(2), rate, rng)
            affected.extend(names)
            return m.group(1) + new_code + m.group(3)

        corrupted = _CODE_BLOCK.sub(_sub, output)
        return corrupted, {"type": ftype, "rate": rate, "fired": bool(affected),
                           "stubbed_functions": affected}

    if ftype == "blank_statements":
        corrupted, blanked = _blank_statements(output, rate, rng)
        return corrupted, {"type": ftype, "rate": rate, "fired": bool(blanked),
                           "stubbed_functions": blanked}

    raise ValueError(f"unknown fault type: {ftype!r}")
