"""Comprehensive QA suite for the five LangGraph multi-agent architectures.

Covers, per the QA strategy:
  7. Graph topology verification (nodes / entry-exit via get_graph())
  8. Routing & handoff correctness (supervisor, network, hierarchical)
  9. State & reducer integrity (parallel Send branches never overwrite)
 10. Safety & failure edge cases (loop guards, malformed routing)
 11. Execution-trace validation via stream(stream_mode="updates")

All LLM interaction is mocked (FakeListChatModel / Stub / Scripted models):
zero network calls, fully deterministic.
"""
from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from langgraph.errors import GraphRecursionError

from langgraph_workflows import (
    StepLimitExceeded,
    build_hierarchical_graph,
    build_map_reduce_graph,
    build_network_graph,
    build_sequential_graph,
    build_supervisor_graph,
)
from langgraph_workflows.hierarchical import TEAMS, TEAM_MEMBERS
from langgraph_workflows.network import ENTRY_PEER, FALLBACK_PEER, PEERS
from langgraph_workflows.supervisor import WORKERS

TASK = {"task": "Produce a launch plan for a solar-powered weather balloon."}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def node_names(graph) -> set:
    """Compiled-graph node names, excluding langgraph's __start__/__end__."""
    return {n for n in graph.get_graph().nodes if not n.startswith("__")}


def edge_pairs(graph) -> set:
    """Edges as *drawn* by get_graph().

    Note: langgraph only renders statically-resolvable edges here. Command /
    Send routing is computed at runtime and is NOT drawn, so wiring that
    depends on dynamic routing must be asserted via :func:`wired_pairs`.
    """
    return {(e.source, e.target) for e in graph.get_graph().edges}


def wired_pairs(graph) -> set:
    """Raw static wiring recorded on the graph builder (authoritative).

    Superset of ``get_graph().edges``: includes every ``add_edge`` the builder
    recorded, even when the node it leaves is only reachable via Command/Send.
    """
    return {(s, t) for s, t in graph.builder.edges}


# ---------------------------------------------------------------------------
# 7. Graph topology verification
# ---------------------------------------------------------------------------

class TestTopology:
    def test_network_topology(self):
        g = build_network_graph(FakeListChatModel(responses=["DONE"]))
        assert node_names(g) == set(PEERS)
        # Single deterministic entry point; every peer is a legal Command target.
        assert ("__start__", ENTRY_PEER) in edge_pairs(g)

    def test_supervisor_topology(self):
        g = build_supervisor_graph(FakeListChatModel(responses=["FINISH"]))
        assert node_names(g) == {"supervisor", *WORKERS}
        assert ("__start__", "supervisor") in edge_pairs(g)

    def test_hierarchical_topology(self):
        g = build_hierarchical_graph(FakeListChatModel(responses=["FINISH"]))
        # Top level sees ONLY teams - members are hidden inside sub-graphs.
        assert node_names(g) == {"top_supervisor", *TEAMS}
        assert ("__start__", "top_supervisor") in edge_pairs(g)
        # Team -> supervisor returns are static wiring (Command targets are
        # runtime-only, so they are asserted on the builder, not the drawing).
        for team in TEAMS:
            assert (team, "top_supervisor") in wired_pairs(g)

    def test_hierarchical_subgraph_topology(self):
        from langgraph_workflows.hierarchical import build_team_graph

        team_g = build_team_graph(FakeListChatModel(responses=["FINISH"]), "research_team", TEAM_MEMBERS["research_team"])
        expected = {"internal_supervisor", "report", *TEAM_MEMBERS["research_team"]}
        assert node_names(team_g) == expected
        assert ("__start__", "internal_supervisor") in edge_pairs(team_g)
        # 'report -> END' is recorded on the builder; get_graph() collapses
        # Command-routed exits, so the static wiring is asserted there.
        assert ("report", "__end__") in wired_pairs(team_g)

    def test_sequential_topology(self):
        g = build_sequential_graph(FakeListChatModel(responses=["ok"]))
        assert node_names(g) == {"planner", "writer", "reviewer"}
        pairs = edge_pairs(g)
        # Strict assembly line: A -> B -> C, plus explicit end.
        assert {("__start__", "planner"), ("planner", "writer"), ("writer", "reviewer"), ("reviewer", "__end__")} <= pairs

    def test_map_reduce_topology(self):
        g = build_map_reduce_graph(FakeListChatModel(responses=["ok"]))
        assert node_names(g) == {"prepare", "worker", "reduce"}
        # Deterministic entry point is drawn by get_graph().
        assert ("__start__", "prepare") in edge_pairs(g)
        # Static gather wiring lives on the builder; the prepare->worker edges
        # are dynamic (one Send per chunk, created at runtime) so they cannot
        # be drawn - the fan-out branch itself is what we can assert here.
        wired = wired_pairs(g)
        assert {("__start__", "prepare"), ("worker", "reduce"), ("reduce", "__end__")} <= wired
        assert "prepare" in g.builder.branches  # conditional Send fan-out registered


# ---------------------------------------------------------------------------
# 8a. Supervisor: exact routing + clean FINISH + trace
# ---------------------------------------------------------------------------

class TestSupervisorRouting:
    def test_routes_to_exact_worker_then_finishes(self, scripted_model, run_trace):
        # Script: dispatch researcher -> (worker output) -> finish.
        llm = scripted_model(["TO: researcher", "Research output here.", "FINISH"])
        g = build_supervisor_graph(llm)

        trace, _ = run_trace(g, TASK)

        # 11. exact execution sequence
        assert trace == ["supervisor", "researcher", "supervisor"]
        # 8. the mocked directive decided the worker, deterministically
        llm.reset()  # rewind the script for the second, state-asserting run
        assert "dispatching researcher" in g.invoke(TASK)["messages"][0].content

    def test_multi_worker_aggregation_and_order(self, run_trace):
        llm = FakeListChatModel(responses=["TO: researcher", "r1", "TO: critic", "c1", "FINISH"])
        g = build_supervisor_graph(llm)

        result = g.invoke(TASK)

        # Reducer integrity: both worker outputs survive, in execution order.
        assert result["results"] == ["researcher: r1", "critic: c1"]
        assert len(result["messages"]) == 5  # 2 dispatches + 2 worker msgs + finish

    def test_malformed_routing_output_terminates_gracefully(self, scripted_model, run_trace):
        # 10. garbage from the supervisor must NOT crash or loop forever.
        llm = scripted_model(["I am not sure what to do", "FINISH"])
        g = build_supervisor_graph(llm)

        trace, _ = run_trace(g, TASK)
        llm.reset()  # rewind so invoke() replays the malformed directive
        result = g.invoke(TASK)

        assert trace == ["supervisor"]  # one bad directive -> immediate clean stop
        assert any("supervisor_error" in r for r in result["results"])
        assert any("malformed routing output" in m.content for m in result["messages"])


# ---------------------------------------------------------------------------
# 8b. Network: peer handoffs transfer state
# ---------------------------------------------------------------------------

class TestNetworkHandoffs:
    def test_peer_chain_transfers_state(self, scripted_model, run_trace):
        # researcher -> writer -> critic -> DONE: every peer replies with a
        # well-formed directive (prose replies would trip the fallback peer
        # and add extra handoff notes, which is covered by other tests).
        llm = scripted_model([
            "HANDOFF TO: writer",  # researcher hands off
            "HANDOFF TO: critic",  # writer hands off
            "DONE",                # critic terminates the network
        ])
        g = build_network_graph(llm)

        trace, _ = run_trace(g, TASK)
        llm.reset()  # rewind so invoke() replays the same script
        result = g.invoke(TASK)

        # 11. decentralized chain executed in the dictated order
        assert trace == ["researcher", "writer", "critic"]
        # 8. state actually moved between peers (handoff audit trail + notes)
        assert result["handoffs"] == ["researcher->writer", "writer->critic", "critic->FINISH"]
        assert len(result["notes"]) == 3  # one note per peer reply
        # every downstream peer saw the shared transcript (state transfer proof)
        assert all("researcher:" in p for p in llm.prompts[-2:])

    def test_malformed_directive_falls_back_instead_of_crashing(self, scripted_model):
        # researcher emits an unknown peer name -> fallback peer takes over
        llm = scripted_model(["HANDOFF TO: nonexistent_peer", "DONE"])
        g = build_network_graph(llm)

        result = g.invoke(TASK)

        assert result["handoffs"][0] == "researcher->" + FALLBACK_PEER
        assert any("invalid directive" in n for n in result["notes"])

    def test_self_handoff_is_rejected(self, scripted_model):
        llm = scripted_model(["HANDOFF TO: researcher", "DONE"])  # researcher -> researcher
        g = build_network_graph(llm)

        result = g.invoke(TASK)

        assert result["handoffs"][0] == "researcher->" + FALLBACK_PEER

    def test_done_token_ends_network(self, scripted_model):
        llm = scripted_model(["DONE"])
        g = build_network_graph(llm)
        result = g.invoke(TASK)
        assert result["handoffs"] == [f"{ENTRY_PEER}->FINISH"]


# ---------------------------------------------------------------------------
# 8c. Hierarchical: enter sub-graph, run internal steps, bubble results up
# ---------------------------------------------------------------------------

class TestHierarchical:
    def test_enters_subgraph_and_bubbles_report_to_top(self, scripted_model, run_trace):
        # Script covers BOTH tiers, in exact call order:
        #   top: dispatch research_team
        #   team: internal_sup -> analyst -> fact_checker -> internal_sup FINISH
        #   top: FINISH
        llm = scripted_model([
            "TO: research_team",                 # top supervisor
            "TO: analyst",                       # team internal supervisor
            "analyst says: helium is viable",    # analyst member
            "TO: fact_checker",                  # internal supervisor
            "fact_checker confirms viability",   # fact_checker member
            "FINISH",                            # internal supervisor done
            "FINISH",                            # top supervisor done
        ])
        g = build_hierarchical_graph(llm)

        top_trace, sub_traces = run_trace(g, TASK, subgraphs=True)
        llm.reset()  # rewind for the state-asserting run
        result = g.invoke(TASK)

        # 11. top-level sequence: supervisor -> team subgraph -> supervisor
        assert top_trace == ["top_supervisor", "research_team", "top_supervisor"]
        # the sub-graph namespace actually ran internal team nodes
        team_steps = [step for steps in sub_traces.values() for step in steps]
        assert "internal_supervisor" in team_steps
        assert "analyst" in team_steps and "fact_checker" in team_steps
        assert "report" in team_steps
        # 8. results bubbled back to the top level
        assert len(result["team_reports"]) == 1
        assert result["team_reports"][0].startswith("research_team report:")
        assert "helium is viable" in result["team_reports"][0]
        # top supervisor was re-invoked AFTER the team finished (sees reports)
        assert "research_team report:" in llm.prompts[-1]

    def test_two_teams_run_and_both_report(self, scripted_model, run_trace):
        llm = scripted_model([
            "TO: research_team", "FINISH",       # team 1 does nothing, reports
            "TO: writing_team", "FINISH",        # team 2 does nothing, reports
            "FINISH",
        ])
        g = build_hierarchical_graph(llm)

        top_trace, _ = run_trace(g, TASK)
        llm.reset()
        result = g.invoke(TASK)

        assert top_trace == ["top_supervisor", "research_team", "top_supervisor", "writing_team", "top_supervisor"]
        assert len(result["team_reports"]) == 2
        assert any("research_team" in r for r in result["team_reports"])
        assert any("writing_team" in r for r in result["team_reports"])

    def test_team_malformed_directive_finishes_team_not_whole_graph(self, scripted_model):
        # internal supervisor emits garbage -> team ends gracefully, top continues
        llm = scripted_model([
            "TO: research_team",
            "gibberish internal directive",
            "FINISH",  # top supervisor finishes
        ])
        g = build_hierarchical_graph(llm)

        result = g.invoke(TASK)

        assert len(result["team_reports"]) == 1
        assert "malformed directive" in result["team_notes"][-1]

    def test_top_level_malformed_directive_stops_cleanly(self, scripted_model):
        llm = scripted_model(["absolutely not a directive"])
        g = build_hierarchical_graph(llm)
        result = g.invoke(TASK)
        assert any("top_supervisor_error" in r for r in result["team_reports"])


# ---------------------------------------------------------------------------
# 4. Sequential pipeline: structured enrichment A -> B -> C
# ---------------------------------------------------------------------------

class TestSequentialPipeline:
    def test_structured_output_enriches_downstream_state(self, scripted_model, run_trace):
        llm = scripted_model([
            '["define scope", "pick hardware", "write checklist"]',  # planner: structured
            "Draft: the balloon plan covers scope, hardware, checklist.",  # writer
            "APPROVED: draft is coherent.",                           # reviewer
        ])
        g = build_sequential_graph(llm)

        trace, _ = run_trace(g, TASK)
        llm.reset()
        result = g.invoke(TASK)

        assert trace == ["planner", "writer", "reviewer"]  # 11. deterministic order
        # A's structured output landed in shared state...
        assert result["outline"] == {"points": ["define scope", "pick hardware", "write checklist"]}
        # ...and B actually consumed it (prompt enrichment proof)...
        assert "define scope" in llm.prompts[1]
        # ...and C consumed B's draft.
        assert "covers scope, hardware, checklist" in llm.prompts[2]
        assert result["review"] == "APPROVED: draft is coherent."

    def test_malformed_planner_output_degrades_gracefully(self, scripted_model):
        # Planner returns prose instead of JSON -> fallback parser, no crash.
        llm = scripted_model(["First we scope it. Then hardware. Then a checklist.", "draft", "ok"])
        g = build_sequential_graph(llm)

        result = g.invoke(TASK)

        assert result["outline"]["points"]  # non-empty fallback plan
        assert result["review"] == "ok"


# ---------------------------------------------------------------------------
# 5 + 9. Map-Reduce: Send fan-out, parallel merge, no overwrites
# ---------------------------------------------------------------------------

class TestMapReduce:
    def test_send_fans_out_and_reduces_all_outputs(self, scripted_model):
        llm = scripted_model(["part-A done", "part-B done", "part-C done"])
        g = build_map_reduce_graph(llm)

        result = g.invoke({**TASK, "chunks": ["alpha", "beta", "gamma"]})

        # 9. every parallel branch's output survived (operator.add, no overwrite)
        assert len(result["results"]) == 3
        assert {r["chunk_id"] for r in result["results"]} == {"chunk_0", "chunk_1", "chunk_2"}
        # dict-merge reducer kept all distinct keys
        assert result["answers"] == {"chunk_0": "part-A done", "chunk_1": "part-B done", "chunk_2": "part-C done"}
        assert result["summary"].count("|") == 2  # reduce merged all three

    def test_parallel_branches_do_not_clobber_reducer_state(self, scripted_model):
        # 5 chunks; each worker writes results/answers/messages concurrently.
        llm = scripted_model([f"finding-{i}" for i in range(5)])
        g = build_map_reduce_graph(llm)

        result = g.invoke({**TASK, "chunks": list("abcde")})

        assert len(result["results"]) == 5
        assert len(result["answers"]) == 5
        # add_messages kept every branch's message (5 workers + 1 reduce)
        assert len([m for m in result["messages"] if m.name != "reduce"]) == 5

    def test_reduce_runs_once_after_barrier(self, scripted_model, run_trace):
        llm = scripted_model(["x", "y", "z"])
        g = build_map_reduce_graph(llm)

        trace, _ = run_trace(g, {**TASK, "chunks": ["1", "2", "3"]})

        # 11. scatter-gather trace: prepare -> workers (parallel) -> reduce -> end
        assert trace[0] == "prepare"
        assert trace[-1] == "reduce"
        assert sorted(trace[1:-1]) == ["worker", "worker", "worker"]

    def test_fanout_is_capped_by_max_workers(self):
        g = build_map_reduce_graph(FakeListChatModel(responses=["ok"]), max_workers=3)
        result = g.invoke({**TASK, "chunks": list("abcdefgh")})  # 8 chunks requested
        assert len(result["results"]) == 3  # fan-out bounded, not unbounded

    def test_task_is_split_when_no_chunks_given(self):
        g = build_map_reduce_graph(FakeListChatModel(responses=["ok"]))
        result = g.invoke({"task": "alpha; beta; gamma"})
        assert result["chunks"] == ["alpha", "beta", "gamma"]
        assert len(result["results"]) == 3


# ---------------------------------------------------------------------------
# 10. Safety: infinite-loop protection (custom guard + recursion_limit)
# ---------------------------------------------------------------------------

class TestLoopSafety:
    def test_network_circular_handoffs_trip_custom_guard(self, stub_model):
        # Every peer hands off to 'writer' forever -> circular routing.
        g = build_network_graph(stub_model("HANDOFF TO: writer"), max_steps=5)
        with pytest.raises(StepLimitExceeded):
            g.invoke(TASK)

    def test_supervisor_ping_pong_trip_custom_guard(self, stub_model):
        # Supervisor always dispatches the same worker forever.
        g = build_supervisor_graph(stub_model("TO: researcher"), max_steps=6)
        with pytest.raises(StepLimitExceeded):
            g.invoke(TASK)

    def test_recursion_limit_backstop_without_custom_guard(self, stub_model):
        # Guard disabled -> langgraph's own recursion_limit must catch the loop.
        g = build_network_graph(stub_model("HANDOFF TO: writer"), max_steps=None)
        with pytest.raises(GraphRecursionError):
            g.invoke(TASK, config={"recursion_limit": 10})

    def test_hierarchical_team_loop_is_contained(self, stub_model):
        # Stubbed model makes the TEAM internal supervisor loop forever.
        from langgraph_workflows.hierarchical import build_team_graph

        team_g = build_team_graph(stub_model("TO: analyst"), "research_team", TEAM_MEMBERS["research_team"], max_steps=5)
        with pytest.raises(StepLimitExceeded):
            team_g.invoke({"task": "loop", "team_notes": []})

    def test_normal_run_never_nears_the_guard(self, scripted_model):
        # Happy path must NOT trip guards (no false positives).
        llm = scripted_model(["TO: researcher", "work", "FINISH"])
        g = build_supervisor_graph(llm, max_steps=50)
        result = g.invoke(TASK)
        assert result["steps"] < 50
        assert result["results"] == ["researcher: work"]
