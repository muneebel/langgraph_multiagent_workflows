"""Five production-ready multi-agent workflow architectures built on LangGraph.

Public surface:
    build_network_graph(llm)        - decentralised peer-to-peer routing
    build_supervisor_graph(llm)     - centralised supervisor + workers
    build_hierarchical_graph(llm)   - top supervisor over internal team graphs
    build_sequential_graph(llm)     - deterministic A -> B -> C pipeline
    build_map_reduce_graph(llm)     - Send-based scatter/gather fan-out

Every builder takes any ``BaseChatModel`` so graphs can be exercised with
fake/mock models at zero cost.
"""
from .common import MAX_HANDOFF_STEPS, StepLimitExceeded, ask, parse_directive
from .hierarchical import HierarchicalState, build_hierarchical_graph
from .map_reduce import MapReduceState, build_map_reduce_graph
from .network import NetworkState, build_network_graph
from .sequential import SequentialState, build_sequential_graph
from .supervisor import SupervisorState, build_supervisor_graph

__all__ = [
    "MAX_HANDOFF_STEPS",
    "StepLimitExceeded",
    "ask",
    "parse_directive",
    "NetworkState",
    "build_network_graph",
    "SupervisorState",
    "build_supervisor_graph",
    "HierarchicalState",
    "build_hierarchical_graph",
    "SequentialState",
    "build_sequential_graph",
    "MapReduceState",
    "build_map_reduce_graph",
]
