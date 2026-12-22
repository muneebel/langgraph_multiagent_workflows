"""Architecture 2 - Supervisor (centralised routing).

A single supervisor LLM node owns all routing: it inspects the shared state,
picks exactly one worker (or finishes), and workers report back via
``Command(goto="supervisor")``. Aggregation happens through reducer-protected
channels, never by overwriting.

Topology::

              +-> researcher -+
    START -> supervisor <-----+----> writer ----+
              |   ^                          |  |
              +-> critic ------+             |  |
              |                             |  |
              +--- (FINISH) -------------> END <-+
"""
from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from .common import MAX_HANDOFF_STEPS, ask, check_step_limit, parse_directive, render_transcript

WORKERS = ("researcher", "writer", "critic")

SUPERVISOR_PROMPT = """You are the supervisor coordinating specialist workers.
Task: {task}

Results collected so far:
{results}

Reply with EXACTLY one line:
  - 'TO: <worker>' to dispatch the next worker (researcher, writer, critic), or
  - 'FINISH' when the task is complete.
"""

WORKER_PROMPT = """You are the '{name}' specialist.
Task: {task}
Transcript:
{transcript}
Do your part and reply with your output in one or two sentences.
"""


class SupervisorState(TypedDict, total=False):
    messages: Annotated[list, add_messages]     # append-only log of every turn
    results: Annotated[list[str], operator.add] # aggregated worker outputs
    steps: Annotated[int, operator.add]         # custom loop-guard counter


def build_supervisor_graph(llm: BaseChatModel, *, max_steps: Optional[int] = MAX_HANDOFF_STEPS):
    """Compile the centralised supervisor graph."""

    def supervisor(state: SupervisorState) -> Command:
        steps = state.get("steps", 0) + 1
        check_step_limit(steps, max_steps)

        reply = ask(
            llm,
            SUPERVISOR_PROMPT.format(
                task=state.get("task", ""),
                results="\n".join(state.get("results", [])) or "(none yet)",
            ),
        )
        target, is_done = parse_directive(reply, handoff_prefix="TO:", done_tokens=("FINISH",))

        if is_done:
            # Clean termination: supervisor declares the task complete.
            return Command(
                goto=END,
                update={
                    "messages": [AIMessage(content="[supervisor] FINISH", name="supervisor")],
                    "steps": 1,
                },
            )

        if target not in WORKERS:
            # Malformed routing output: graceful shutdown with an error note
            # rather than an unhandled exception or an infinite retry loop.
            return Command(
                goto=END,
                update={
                    "messages": [
                        AIMessage(content=f"[supervisor] malformed routing output: {reply!r}", name="supervisor")
                    ],
                    "results": ["supervisor_error: malformed routing output"],
                    "steps": 1,
                },
            )

        # Route to exactly one worker; the worker will Command back to us.
        return Command(
            goto=target,
            update={"messages": [AIMessage(content=f"[supervisor] dispatching {target}", name="supervisor")], "steps": 1},
        )

    def make_worker(name: str):
        def worker(state: SupervisorState) -> Command:
            output = ask(
                llm,
                WORKER_PROMPT.format(name=name, task=state.get("task", ""), transcript=render_transcript(state)),
            )
            # Work product is *appended* (operator.add) - supervisors can run
            # many workers without any branch overwriting another's output.
            return Command(
                goto="supervisor",  # report back to the central router
                update={
                    "messages": [AIMessage(content=f"[{name}] {output}", name=name)],
                    "results": [f"{name}: {output}"],
                    "steps": 1,
                },
            )

        return worker

    builder = StateGraph(SupervisorState)
    builder.add_node("supervisor", supervisor)
    for worker_name in WORKERS:
        builder.add_node(worker_name, make_worker(worker_name))

    builder.add_edge(START, "supervisor")
    return builder.compile()
