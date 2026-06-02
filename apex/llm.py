"""Central LLM factory.

APEX examiner/judge  →  gpt-4o        (stronger: evaluates the workflow)
Target workflow agents →  gpt-4o-mini  (weaker: the system being evaluated)
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def get_examiner_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        api_key=os.environ["OPENAI_API_KEY"],
    )


def get_workflow_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.environ["OPENAI_API_KEY"],
    )
