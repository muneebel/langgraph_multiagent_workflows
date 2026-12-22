"""Shared building blocks for the five multi-agent workflow architectures.

Every graph in this package is built from the same small set of primitives so
that the architectures stay modular, testable and cheap to mock:

* ``ask``            - the single seam through which every LLM call flows.
* ``parse_directive``- tolerant parser for text-based routing decisions.
* ``check_step_limit``- custom iteration guard (fail-fast against loops).
* ``render_transcript``- compact view of shared state for prompts.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from langchain_core.language_models import BaseChatModel

#: Default custom guard. Graphs also honour langgraph's own ``recursion_limit``
#: config as a backstop, but this counter is deterministic and graph-agnostic.
MAX_HANDOFF_STEPS: int = 12


class StepLimitExceeded(RuntimeError):
    """Raised when the custom step guard trips before the agents converge.

    This is the explicit, deterministic alternative to langgraph's
    ``GraphRecursionError``: it fires based on *application* steps (peer
    handoffs / supervisor routing decisions) rather than supersteps, so it
    catches circular handoff patterns even when ``recursion_limit`` is huge.
    """


def ask(llm: BaseChatModel, prompt: str) -> str:
    """The one and only place a graph talks to an LLM.

    Accepting *any* ``BaseChatModel`` (real or fake) keeps the graphs trivially
    testable: pass ``FakeListChatModel`` / a stub and nothing hits the network.
    """
    content = llm.invoke(prompt).content
    return content if isinstance(content, str) else str(content)


def parse_directive(
    text: Optional[str],
    *,
    handoff_prefix: str = "HANDOFF TO:",
    done_tokens: Tuple[str, ...] = ("DONE", "FINISH"),
) -> Tuple[Optional[str], bool]:
    """Parse a routing directive out of free-form LLM text.

    Returns ``(target, is_done)``:
      * ``("writer", False)``  - a well-formed handoff directive.
      * ``(None, True)``       - the agent asked to stop.
      * ``(None, False)``      - MALFORMED: callers must apply their fallback.

    We deliberately route over plain text instead of tool-calls so the same
    parser works with every chat model, including fake/mock ones that do not
    support ``bind_tools``.
    """
    stripped = (text or "").strip()
    upper = stripped.upper()
    if any(token in upper for token in done_tokens):
        return None, True
    match = re.search(
        re.escape(handoff_prefix) + r"\s*([A-Za-z0-9_\-]+)", stripped, re.IGNORECASE
    )
    if match:
        return match.group(1).lower(), False
    return None, False


def check_step_limit(steps: int, max_steps: Optional[int]) -> None:
    """Fail fast when the custom iteration guard is exhausted."""
    if max_steps is not None and steps >= max_steps:
        raise StepLimitExceeded(
            f"custom step guard tripped: {steps} >= {max_steps}; "
            "agents appear to be in a routing loop"
        )


def render_transcript(state: dict, limit: int = 6) -> str:
    """Render the tail of the shared message log for downstream prompts."""
    rows = []
    for msg in state.get("messages", [])[-limit:]:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        rows.append(f"{getattr(msg, 'name', None) or 'unknown'}: {content}")
    return "\n".join(rows) or "(no prior messages)"
