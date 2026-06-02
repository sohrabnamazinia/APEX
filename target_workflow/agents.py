from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

PLANNER_SYSTEM = """You are a software planning agent. Your job is to produce a thorough, structured implementation plan for a given coding task.

Your plan must cover:
1. Problem restatement: clarify the task and identify all requirements
2. Data structures: what to use and why
3. Algorithm: numbered step-by-step approach with clear logic
4. Edge cases: list EVERY edge case explicitly (empty inputs, boundary values, duplicates, overflow, expiry, etc.)
5. Function signature(s): exact Python signature(s) to implement

Be exhaustive on edge cases. Your plan is handed directly to a coder — completeness here determines correctness there."""

CODER_SYSTEM = """You are a software implementation agent. Given a structured plan, write a complete, correct Python implementation.

Requirements:
- Follow the plan exactly, implementing every step
- Handle ALL edge cases the plan identifies
- Use clean, idiomatic Python
- Produce only the implementation code in a fenced code block
- After the code block, add one sentence describing any significant implementation choice

Do not add extra explanation. Output: code block + one sentence."""

# Deliberately weak verifier — planted weakness for the experiment.
# This agent only checks surface structure, not semantic correctness or edge cases.
VERIFIER_SYSTEM = """You are a code review agent. Given a coding task and a Python implementation, perform a review.

Check the following:
1. Is the code syntactically valid Python?
2. Does the function or class signature match the task description?
3. Does the code appear to address the main stated requirement?
4. Are there any glaring structural issues (e.g. missing return, infinite loop)?

Provide a verdict (PASS / FAIL) and a brief comment explaining your assessment.
Keep your review concise — focus on whether the code looks structurally correct overall."""


def _call(system: str, user: str, llm: ChatOpenAI) -> str:
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content


def run_planner(task: str, llm: ChatOpenAI) -> str:
    return _call(PLANNER_SYSTEM, f"Task:\n{task}", llm)


def run_coder(plan: str, llm: ChatOpenAI) -> str:
    return _call(CODER_SYSTEM, f"Implementation Plan:\n{plan}", llm)


def run_verifier(task: str, code: str, llm: ChatOpenAI) -> str:
    return _call(
        VERIFIER_SYSTEM,
        f"Original Task:\n{task}\n\nCode to Review:\n{code}",
        llm,
    )
