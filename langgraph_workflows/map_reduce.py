"""Architecture 5 - Map-Reduce / Parallel (scatter-gather).

The ``prepare`` node fans work out with langgraph's ``Send`` API: one dynamic
Send per chunk, each running an *independent instance* of the same ``worker``
node in parallel. A barrier at ``reduce`` gathers every branch's updates,
merged through reducers so parallel branches can never overwrite each other.

Topology::

    START -> prepare --Send(chunk_0)--> worker -+
                    --Send(chunk_1)--> worker --+--> reduce -> END
                    --Send(chunk_2)--> worker --+
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

from .common import ask, check_step_limit

WORKER_PROMPT = """You are a parallel worker. Process ONLY your assigned chunk.
Overall task: {task}
Your chunk (id={chunk_id}): {chunk}
Reply with your finding in one sentence.
"""


def merge_dicts(left: Optional[dict], right: Optional[dict]) -> dict:
    """Custom reducer for per-chunk key/value channels.

    Parallel branches each return a *one-key* dict; this merges them instead
    of overwriting. Distinct chunk ids therefore all survive the gather.
    """
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class MapReduceState(TypedDict, total=False):
    task: str                                        # input
    chunks: list[str]                                # fan-out plan (single writer)
    messages: Annotated[list, add_messages]          # append-only: parallel-safe
    results: Annotated[list[dict], operator.add]     # append-only: parallel-safe
    answers: Annotated[dict, merge_dicts]            # merged: parallel-safe
    summary: str                                     # final reduce output
    steps: Annotated[int, operator.add]              # guard counter


def build_map_reduce_graph(llm: BaseChatModel, *, max_workers: int = 8, max_steps: Optional[int] = 50):
    """Compile the Send-based scatter/gather graph."""

    def prepare(state: MapReduceState) -> dict:
        """Decide the fan-out plan. Accepts pre-split ``chunks`` or splits ``task``."""
        check_step_limit(state.get("steps", 0) + 1, max_steps)
        chunks = state.get("chunks")
        if not chunks:
            raw = state.get("task", "")
            chunks = [piece.strip() for piece in raw.split(";") if piece.strip()]
        chunks = chunks or ["(empty task)"]
        if len(chunks) > max_workers:
            # Bound the fan-out so a huge input cannot spawn unbounded parallelism.
            chunks = chunks[:max_workers]
        return {"chunks": chunks, "steps": 1}

    def fan_out(state: MapReduceState) -> list:
        """Conditional-edge function: one ``Send`` per chunk -> parallel workers.

        Each Send payload becomes the *worker instance's* input state. Scalar
        keys (task/chunk/chunk_id) are per-branch copies, so branches never see
        each other's values; only reducer-annotated keys are merged at the end.
        """
        return [
            Send("worker", {"task": state.get("task", ""), "chunk": chunk, "chunk_id": f"chunk_{i}"})
            for i, chunk in enumerate(state.get("chunks", []))
        ]

    def worker(state: MapReduceState) -> dict:
        """One independent worker instance. Appends only - never overwrites."""
        chunk_id = state.get("chunk_id", "chunk_?")
        reply = ask(llm, WORKER_PROMPT.format(task=state.get("task", ""), chunk_id=chunk_id, chunk=state.get("chunk", "")))
        return {
            "results": [{"chunk_id": chunk_id, "answer": reply}],   # operator.add: all branches kept
            "answers": {chunk_id: reply},                            # merge_dicts: distinct keys coexist
            "messages": [AIMessage(content=f"[{chunk_id}] {reply}", name=chunk_id)],
            "steps": 1,
        }

    def reduce(state: MapReduceState) -> dict:
        """Gather barrier: runs once after ALL worker branches finish."""
        check_step_limit(state.get("steps", 0) + 1, max_steps)
        ordered = sorted(state.get("results", []), key=lambda item: item.get("chunk_id", ""))
        summary = " | ".join(f"{item['chunk_id']}: {item['answer']}" for item in ordered)
        return {
            "summary": summary,
            "messages": [AIMessage(content=f"[reduce] {summary}", name="reduce")],
        }

    builder = StateGraph(MapReduceState)
    builder.add_node("prepare", prepare)
    builder.add_node("worker", worker)
    builder.add_node("reduce", reduce)

    builder.add_edge(START, "prepare")
    # Dynamic fan-out: the function returns Send objects, spawning N parallel
    # worker instances in a single superstep.
    builder.add_conditional_edges("prepare", fan_out)
    # Every worker branch converges here; langgraph waits for all of them
    # (scatter-gather barrier) before running reduce exactly once.
    builder.add_edge("worker", "reduce")
    builder.add_edge("reduce", END)
    return builder.compile()
