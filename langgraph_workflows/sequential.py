"""Architecture 4 - Sequential / Pipeline (assembly line).

A deterministic linear chain: Agent A's *structured* output enriches the shared
state, which Agent B consumes to produce Agent C's input. No routing, no LLM
decisions about control flow - plain edges make the pipeline reproducible.

Topology::

    START -> planner --(structured outline)--> writer --(draft)--> reviewer -> END
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .common import ask, check_step_limit, render_transcript

PLANNER_PROMPT = """You are the planning agent. Break the task into exactly three concise points.
Task: {task}

Reply with ONLY a JSON array of three strings, e.g. ["point one", "point two", "point three"].
"""

WRITER_PROMPT = """You are the writer agent. Using the plan below, write a short section.
Task: {task}
Plan (JSON): {outline}
"""

REVIEWER_PROMPT = """You are the reviewer agent. Review the draft and give a verdict.
Task: {task}
Draft: {draft}
"""


class SequentialState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    task: str                       # input, set once
    outline: dict                   # Agent A's structured output (single writer -> plain key)
    draft: str                      # Agent B's output, consumed by Agent C
    review: str                     # Agent C's output (final product)
    steps: Annotated[int, operator.add]  # guard counter (pipeline is loop-free, but kept uniform)


def parse_outline(text: str) -> dict:
    """Parse Agent A's structured output, with a tolerant fallback.

    A well-formed reply is a JSON array of strings. Anything else (prose,
    broken JSON, empty string) degrades gracefully into a single-point plan
    instead of raising - the pipeline must never die on a bad model day.
    """
    try:
        data = json.loads(text)
        if isinstance(data, list) and data:
            return {"points": [str(item) for item in data]}
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    lines = [line.strip(" -\t") for line in (text or "").splitlines() if line.strip()]
    return {"points": lines or ["(no plan produced)"]}


def build_sequential_graph(llm: BaseChatModel, *, max_steps: Optional[int] = 10):
    """Compile the deterministic A -> B -> C pipeline."""

    def planner(state: SequentialState) -> dict:
        check_step_limit(state.get("steps", 0) + 1, max_steps)
        reply = ask(llm, PLANNER_PROMPT.format(task=state.get("task", "")))
        outline = parse_outline(reply)
        # Structured output enriches shared state for the next stage.
        return {
            "outline": outline,
            "messages": [AIMessage(content=f"[planner] {reply}", name="planner")],
            "steps": 1,
        }

    def writer(state: SequentialState) -> dict:
        check_step_limit(state.get("steps", 0) + 1, max_steps)
        outline = state.get("outline", {})
        draft = ask(llm, WRITER_PROMPT.format(task=state.get("task", ""), outline=json.dumps(outline)))
        return {
            "draft": draft,
            "messages": [AIMessage(content=f"[writer] {draft}", name="writer")],
            "steps": 1,
        }

    def reviewer(state: SequentialState) -> dict:
        check_step_limit(state.get("steps", 0) + 1, max_steps)
        review = ask(llm, REVIEWER_PROMPT.format(task=state.get("task", ""), draft=state.get("draft", ""), transcript=render_transcript(state)))
        return {
            "review": review,
            "messages": [AIMessage(content=f"[reviewer] {review}", name="reviewer")],
            "steps": 1,
        }

    builder = StateGraph(SequentialState)
    builder.add_node("planner", planner)
    builder.add_node("writer", writer)
    builder.add_node("reviewer", reviewer)

    # Deterministic assembly line: fixed edges, no conditional routing.
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_edge("reviewer", END)
    return builder.compile()
