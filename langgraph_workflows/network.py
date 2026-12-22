"""Architecture 1 - Network (decentralised).

No central router: every peer is an autonomous node that decides *which peer
should act next* (or whether to stop) and hands off with ``Command(goto=...,
update=...)``. State transfers peer-to-peer through shared, reducer-protected
channels, so handoffs never clobber each other.

Topology::

    START -> researcher --Command--> writer --Command--> critic --Command--> END
                ^                      |                   |
                +----------------------+-------------------+   (any peer -> any peer)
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

PEERS = ("researcher", "writer", "critic")
ENTRY_PEER = "researcher"  # designated entry point; peers then self-organise
FALLBACK_PEER = "critic"   # where malformed / self / unknown handoffs escalate

PEER_PROMPT = """You are the '{peer}' agent in a decentralised peer network.
Task: {task}

Shared transcript so far:
{transcript}

Reply with EXACTLY one line:
  - 'HANDOFF TO: <peer>' to pass the work to another peer (researcher, writer, critic), or
  - 'DONE' when you believe the task is complete.
"""


class NetworkState(TypedDict, total=False):
    """Shared blackboard. Reducers make concurrent/sequential appends safe."""

    messages: Annotated[list, add_messages]      # append-only conversation log
    notes: Annotated[list[str], operator.add]    # free-form findings accumulate
    handoffs: Annotated[list[str], operator.add] # audit trail of peer->peer transfers
    steps: Annotated[int, operator.add]          # custom loop-guard counter


def build_network_graph(llm: BaseChatModel, *, max_steps: Optional[int] = MAX_HANDOFF_STEPS):
    """Compile the decentralised peer network.

    Args:
        llm: any chat model; used by every peer (swap in a fake for tests).
        max_steps: custom iteration guard. ``None`` disables it and relies on
            langgraph's ``recursion_limit`` instead.
    """

    def make_peer(name: str):
        """Factory: each peer is a node that reads shared state and Command-routes."""

        def peer(state: NetworkState) -> Command:
            # --- custom guard: count this peer visit BEFORE doing any work ---
            steps = state.get("steps", 0) + 1
            check_step_limit(steps, max_steps)

            reply = ask(
                llm,
                PEER_PROMPT.format(
                    peer=name, task=state.get("task", ""), transcript=render_transcript(state)
                ),
            )
            target, is_done = parse_directive(reply, done_tokens=("DONE",))

            update: dict = {
                "messages": [AIMessage(content=f"[{name}] {reply}", name=name)],
                "notes": [f"{name}: {reply}"],
                "steps": 1,  # operator.add merges this into the running counter
            }

            if is_done:
                # Peer is satisfied -> terminate the whole network.
                update["handoffs"] = [f"{name}->FINISH"]
                return Command(goto=END, update=update)

            if target is None or target == name or target not in PEERS:
                # Malformed / self / unknown directive: fall back instead of crashing.
                if name == FALLBACK_PEER:
                    target = None  # the fallback peer itself got bad input: stop
                    update["notes"].append(f"{name}: invalid directive -> terminating")
                else:
                    target = FALLBACK_PEER
                    update["notes"].append(f"{name}: invalid directive -> fallback to {FALLBACK_PEER}")

            if target is None:
                update["handoffs"] = [f"{name}->FINISH"]
                return Command(goto=END, update=update)

            # --- the actual decentralised handoff: state + control in one object ---
            update["handoffs"] = [f"{name}->{target}"]
            return Command(goto=target, update=update)

        return peer

    builder = StateGraph(NetworkState)
    for peer_name in PEERS:
        builder.add_node(peer_name, make_peer(peer_name))

    # Deterministic entry point; after this, routing is fully peer-driven.
    builder.add_edge(START, ENTRY_PEER)
    return builder.compile()
