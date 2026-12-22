"""Architecture 3 - Hierarchical (multi-tier teams).

A top-level supervisor routes to *team sub-graphs*. Each team is itself a
compiled StateGraph with its own internal supervisor and worker nodes, so a
top-level "worker" can be an entire autonomous sub-team. Team outputs bubble
back up through shared reducer channels and the top supervisor decides FINISH.

Topology::

    START -> top_supervisor --Command--> research_team (sub-graph)
                ^                        |  internal_sup -> analyst
                |                        |  internal_sup -> fact_checker
                |                        +-> report -> (sub-graph END)
                +---- writing_team (sub-graph, same shape) ----+
                +---- critic_team   (sub-graph, same shape) ----+
                +---- FINISH --> END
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

TEAMS = ("research_team", "writing_team", "critic_team")

# Members of each sub-team. The top supervisor never sees these - they are
# internal to each team sub-graph (that is the point of the hierarchy).
TEAM_MEMBERS = {
    "research_team": ("analyst", "fact_checker"),
    "writing_team": ("drafter", "editor"),
    "critic_team": ("reviewer", "risk_checker"),
}

TOP_PROMPT = """You are the top-level supervisor managing specialist teams.
Task: {task}

Team reports so far:
{reports}

Reply with EXACTLY one line:
  - 'TO: <team>' to dispatch a team (research_team, writing_team, critic_team), or
  - 'FINISH' when the task is complete.
"""

TEAM_SUPER_PROMPT = """You are the internal supervisor of the '{team}' team.
Task: {task}

Team notes so far:
{notes}

Reply with EXACTLY one line:
  - 'TO: <member>' to dispatch a team member ({members}), or
  - 'FINISH' when this team's part is complete.
"""

MEMBER_PROMPT = """You are '{member}' on the '{team}' team.
Task: {task}
Team notes:
{notes}
Do your part and reply in one or two sentences.
"""


class HierarchicalState(TypedDict, total=False):
    """Top-level shared state. Teams read/write the same reducer channels."""

    messages: Annotated[list, add_messages]
    team_notes: Annotated[list[str], operator.add]     # shared scratchpad teams write to
    team_reports: Annotated[list[str], operator.add]   # final per-team summaries
    steps: Annotated[int, operator.add]                # custom loop-guard counter


class TeamState(TypedDict, total=False):
    """State *inside* a team sub-graph.

    Deliberately a subset of :class:`HierarchicalState` with identical
    reducers, so when the sub-graph is mounted as a node its updates merge
    cleanly back into the parent (messages/notes/reports append, never clash).
    """

    messages: Annotated[list, add_messages]
    team_notes: Annotated[list[str], operator.add]
    team_reports: Annotated[list[str], operator.add]
    # NOTE: the step counter is shared with the parent state, so the team's
    # internal count is merged back additively. That makes the guard slightly
    # conservative (top + team steps accumulate) but strictly monotonic.
    steps: Annotated[int, operator.add]


def build_team_graph(llm: BaseChatModel, team_name: str, members: tuple, *, max_steps: Optional[int] = 8):
    """Compile one team sub-graph: internal supervisor -> members -> report."""

    def internal_supervisor(state: TeamState) -> Command:
        # Team-level guard: catches loops *inside* a team even if the top-level
        # recursion_limit is set very high.
        steps = state.get("steps", 0) + 1
        check_step_limit(steps, max_steps)

        reply = ask(
            llm,
            TEAM_SUPER_PROMPT.format(
                team=team_name,
                task=state.get("task", ""),
                notes="\n".join(state.get("team_notes", [])) or "(none yet)",
                members=", ".join(members),
            ),
        )
        target, is_done = parse_directive(reply, handoff_prefix="TO:", done_tokens=("FINISH",))

        if is_done:
            # Team is done: hand off to the deterministic report node, then END.
            return Command(goto="report", update={"steps": 1})

        if target not in members:
            # Malformed internal directive: finish this team gracefully instead
            # of looping or crashing the whole hierarchy.
            return Command(
                goto="report",
                update={"steps": 1, "team_notes": [f"{team_name}/internal_sup: malformed directive -> finishing team"]},
            )

        return Command(goto=target, update={"steps": 1})

    def make_member(member: str):
        def member_node(state: TeamState) -> Command:
            output = ask(
                llm,
                MEMBER_PROMPT.format(
                    member=member, team=team_name, task=state.get("task", ""),
                    notes="\n".join(state.get("team_notes", [])) or "(none yet)",
                ),
            )
            # Append inside the team; bubbles up to the parent via the shared
            # team_notes / messages channels when the sub-graph finishes.
            return Command(
                goto="internal_supervisor",
                update={
                    "messages": [AIMessage(content=f"[{team_name}/{member}] {output}", name=member)],
                    "team_notes": [f"{team_name}/{member}: {output}"],
                    "steps": 1,
                },
            )

        return member_node

    def report(state: TeamState) -> dict:
        """Deterministic (no LLM) summariser: turns team notes into a report."""
        notes = state.get("team_notes", [])
        team_lines = [n for n in notes if n.startswith(f"{team_name}/")]
        summary = f"{team_name} report: " + ("; ".join(team_lines) if team_lines else "no contributions")
        return {
            "team_reports": [summary],
            "messages": [AIMessage(content=f"[{team_name}] {summary}", name=team_name)],
        }

    builder = StateGraph(TeamState)
    builder.add_node("internal_supervisor", internal_supervisor)
    for member in members:
        builder.add_node(member, make_member(member))
    builder.add_node("report", report)

    builder.add_edge(START, "internal_supervisor")
    builder.add_edge("report", END)
    return builder.compile()


def build_hierarchical_graph(llm: BaseChatModel, *, max_steps: Optional[int] = MAX_HANDOFF_STEPS):
    """Compile the two-tier hierarchy: top supervisor over team sub-graphs."""

    def top_supervisor(state: HierarchicalState) -> Command:
        steps = state.get("steps", 0) + 1
        check_step_limit(steps, max_steps)

        reply = ask(
            llm,
            TOP_PROMPT.format(
                task=state.get("task", ""),
                reports="\n".join(state.get("team_reports", [])) or "(none yet)",
            ),
        )
        target, is_done = parse_directive(reply, handoff_prefix="TO:", done_tokens=("FINISH",))

        if is_done:
            return Command(
                goto=END,
                update={"messages": [AIMessage(content="[top_supervisor] FINISH", name="top_supervisor")], "steps": 1},
            )

        if target not in TEAMS:
            # Malformed top-level directive: graceful shutdown, never a crash.
            return Command(
                goto=END,
                update={
                    "messages": [AIMessage(content=f"[top_supervisor] malformed routing output: {reply!r}", name="top_supervisor")],
                    "team_reports": ["top_supervisor_error: malformed routing output"],
                    "steps": 1,
                },
            )

        return Command(goto=target, update={"messages": [AIMessage(content=f"[top_supervisor] dispatching {target}", name="top_supervisor")], "steps": 1})

    def make_team_node(team_name: str, team_graph):
        """Wrap a compiled team sub-graph as a plain parent-graph node.

        The team executes against a FRESH local state and only its *delta*
        (messages / notes / report) bubbles back up into the parent's
        reducer channels. We deliberately do NOT mount the sub-graph directly
        as a node: a mounted sub-graph inherits the parent's shared channels,
        and langgraph re-applies the sub-graph's full final value when merging
        it back - which double-counts any value the parent already held
        (e.g. an earlier team's report would be added twice).
        """
        def team_node(state: HierarchicalState) -> dict:
            local = team_graph.invoke({
                "task": state.get("task", ""),
                "messages": [],
                "team_notes": [],
                "steps": 0,
            })
            return {
                "messages": local.get("messages", []),        # add_messages: append-only
                "team_notes": local.get("team_notes", []),    # operator.add: append-only
                "team_reports": local.get("team_reports", []),
                "steps": 1,  # one parent-level step per team visit
            }
        return team_node

    builder = StateGraph(HierarchicalState)
    builder.add_node("top_supervisor", top_supervisor)

    # Each team is an autonomous sub-graph hidden behind a node facade: its
    # internal supervisor/workers are invisible to the top level; only the
    # team's final updates bubble back up through the parent's reducers.
    for team_name in TEAMS:
        team_graph = build_team_graph(llm, team_name, TEAM_MEMBERS[team_name])
        builder.add_node(team_name, make_team_node(team_name, team_graph))
        # After the sub-graph completes, control returns to the top supervisor.
        builder.add_edge(team_name, "top_supervisor")

    builder.add_edge(START, "top_supervisor")
    return builder.compile()
