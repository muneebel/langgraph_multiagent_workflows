"""Shared deterministic mocks + execution-trace helper.

Everything here is zero-cost: no network, no API keys, fully reproducible.
"""
from __future__ import annotations

from typing import List

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class StubChatModel(BaseChatModel):
    """Always returns the same canned response.

    Ideal for stress tests: force circular handoffs and watch the step guard
    (or langgraph's recursion_limit) trip.
    """

    response: str = "stub response"

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.response))])


class ScriptedChatModel(BaseChatModel):
    """Pops responses in order; repeats the LAST response once exhausted.

    Also records every prompt so tests can assert what downstream agents saw
    (e.g. that the writer really received the planner's structured outline).
    """

    responses: List[str] = ["ok"]
    _index: int = PrivateAttr(default=0)
    _prompts: List[str] = PrivateAttr(default_factory=list)

    @property
    def prompts(self) -> List[str]:
        """Every prompt this model has received, in call order."""
        return self._prompts

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        prompt = messages[-1].content if messages else ""
        if not isinstance(prompt, str):
            prompt = str(prompt)
        self._prompts.append(prompt)
        idx = min(self._index, len(self.responses) - 1)
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.responses[idx]))])

    def reset(self) -> None:
        """Rewind the script so a second run replays it deterministically."""
        self._index = 0


@pytest.fixture
def stub_model():
    """Factory fixture: StubChatModel with a canned response."""
    def _make(response: str = "stub response") -> BaseChatModel:
        return StubChatModel(response=response)
    return _make


@pytest.fixture
def scripted_model():
    """Factory fixture: ScriptedChatModel with an explicit call script."""
    def _make(responses: List[str]) -> ScriptedChatModel:
        return ScriptedChatModel(responses=responses)
    return _make


@pytest.fixture
def run_trace():
    """Run a graph with ``stream_mode="updates"`` and capture node order.

    Returns ``(top_trace, sub_traces)`` where:
      * ``top_trace``  - ordered list of top-level node names executed.
      * ``sub_traces`` - ``{namespace_tuple: [node names]}`` for sub-graph
        executions (populated when ``subgraphs=True``).
    """

    def _run(graph, input_, subgraphs: bool = False, **config):
        top: List[str] = []
        subs: dict = {}
        stream = graph.stream(input_, stream_mode="updates", subgraphs=subgraphs, **config)
        for item in stream:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple):
                namespace, chunk = item
            else:
                namespace, chunk = (), item
            for node_name in chunk:
                if node_name.startswith("__"):  # internal channels, not real nodes
                    continue
                if namespace:
                    subs.setdefault(namespace, []).append(node_name)
                else:
                    top.append(node_name)
        return top, subs

    return _run
