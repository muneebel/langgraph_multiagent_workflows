# LangGraph Multi-Agent Workflow Architectures

Production-ready implementations of the 5 core multi-agent workflow patterns in
**LangGraph** (tested against `langgraph==1.1.10`, `langchain-core==1.5.0`), plus a
deterministic, zero-cost pytest suite (no live API calls).

## Architectures (`langgraph_workflows/`)

| Module             | Pattern                            | Entry point                                        |
|--------------------|------------------------------------|----------------------------------------------------|
| `network.py`       | Network (decentralised peers)      | `build_network_graph(llm)`                         |
| `supervisor.py`    | Supervisor (centralised routing)   | `build_supervisor_graph(llm)`                      |
| `hierarchical.py`  | Hierarchical (multi-tier teams)    | `build_hierarchical_graph(llm)`                    |
| `sequential.py`    | Sequential / pipeline (assembly line)| `build_sequential_graph(llm)`                    |
| `map_reduce.py`    | Map-Reduce / parallel (`Send` API) | `build_map_reduce_graph(llm, max_workers=8)`       |
| `common.py`        | Shared state helpers, directive parser, step guard | -                                |

Every builder accepts any `BaseChatModel` instance and returns a compiled `StateGraph`,
so graphs are trivially testable with mock models. State uses `TypedDict` with explicit
`Annotated` reducers (`operator.add`, `add_messages`, custom `merge_dicts`); handoffs use
`Command(goto=..., update=...)`; loop safety comes from a custom `max_steps` guard
(`StepLimitExceeded`) with langgraph's `recursion_limit` as a backstop.

## Install

```bash
pip install -r requirements.txt
```

## Run tests

```bash
python -m pytest tests/ -q        # 29 passed, fully offline & deterministic
```

## Quick start

```python
from langchain_openai import ChatOpenAI
from langgraph_workflows import build_supervisor_graph

graph = build_supervisor_graph(ChatOpenAI(model="gpt-4o-mini"))
result = graph.invoke({"task": "Produce a launch plan for a solar-powered weather balloon."})
print(result["messages"][-1].content)
```
