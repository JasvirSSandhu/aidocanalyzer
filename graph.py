"""
graph.py — Wires the six agents into a LangGraph StateGraph.

    START → ingestion → knowledge_graph → alignment → analyzer → critic
                                                        ▲          │
                                                        └─ retry ──┤  (rejected findings, max 1 retry)
                                                                   └─ accept → report → END

LangGraph concepts (viva point):
  * State  — a typed dictionary (ContractState) shared by all nodes.
  * Node   — a Python function: takes the state, returns the keys it updates.
  * Edge   — which node runs next. A *conditional* edge picks the next node at run time
             (here: the Critic decides between "retry the Analyzer" and "write the report").
  * Reducer — how an update is merged. `logs` uses operator.add, so every agent APPENDS lines
             instead of overwriting them.
"""

from __future__ import annotations

import operator
import uuid
from datetime import datetime
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

import agents
from llm_client import LLMClient, get_llm


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Reducer for agent_timings: merge the new timings into the existing ones."""
    return {**(left or {}), **(right or {})}


class ContractState(TypedDict, total=False):
    # inputs
    run_id: str
    doc_a_name: str
    doc_b_name: str
    doc_a_text: str
    doc_b_text: str
    settings: dict[str, Any]
    # ingestion
    clauses_a: list[dict[str, Any]]
    clauses_b: list[dict[str, Any]]
    index_info: dict[str, Any]
    # knowledge graph
    kg_a: dict[str, Any]
    kg_b: dict[str, Any]
    entity_diff: list[dict[str, Any]]
    kg_inconsistencies: list[dict[str, Any]]
    # alignment
    alignments: list[dict[str, Any]]
    score_matrix: dict[str, Any]
    missing: list[dict[str, Any]]
    added: list[dict[str, Any]]
    # analysis + verification
    findings: list[dict[str, Any]]
    rejected_findings: list[dict[str, Any]]
    critic_feedback: list[dict[str, Any]]
    critic_decision: str
    critic_log: Annotated[list[dict[str, Any]], operator.add]
    retry_count: int
    # report
    executive_summary: str
    overall_risk: str
    risk_score: int
    report_markdown: str
    report_paths: dict[str, str]
    llm_mode: str
    llm_label: str
    logs: Annotated[list[str], operator.add]
    agent_timings: Annotated[dict[str, float], merge_dicts]


NODE_LABELS = {
    "ingestion_agent": "Ingestion & Clause-Chunking Agent",
    "knowledge_graph_agent": "Knowledge Graph Agent",
    "alignment_agent": "Alignment & Retrieval Agent",
    "analyzer_agent": "Diff & Inconsistency Analyzer Agent",
    "critic_agent": "Critic / Verification Agent",
    "report_agent": "Executive Summary & Disclaimer Agent",
}


def build_graph():
    """Create and compile the StateGraph."""
    builder = StateGraph(ContractState)
    builder.add_node("ingestion_agent", agents.ingestion_agent)
    builder.add_node("knowledge_graph_agent", agents.knowledge_graph_agent)
    builder.add_node("alignment_agent", agents.alignment_agent)
    builder.add_node("analyzer_agent", agents.analyzer_agent)
    builder.add_node("critic_agent", agents.critic_agent)
    builder.add_node("report_agent", agents.report_agent)

    builder.add_edge(START, "ingestion_agent")
    builder.add_edge("ingestion_agent", "knowledge_graph_agent")
    builder.add_edge("knowledge_graph_agent", "alignment_agent")
    builder.add_edge("alignment_agent", "analyzer_agent")
    builder.add_edge("analyzer_agent", "critic_agent")
    builder.add_conditional_edges("critic_agent", agents.route_after_critic,
                                  {"retry": "analyzer_agent", "accept": "report_agent"})
    builder.add_edge("report_agent", END)
    return builder.compile()


_COMPILED = None


def get_graph():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = build_graph()
    return _COMPILED


def initial_state(doc_a_text: str, doc_b_text: str, doc_a_name: str = "Doc A", doc_b_name: str = "Doc B",
                  settings: dict[str, Any] | None = None) -> ContractState:
    run_id = f"{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    return ContractState(run_id=run_id, doc_a_name=doc_a_name, doc_b_name=doc_b_name, doc_a_text=doc_a_text,
                         doc_b_text=doc_b_text, settings=settings or {}, retry_count=0, findings=[],
                         rejected_findings=[], critic_feedback=[], critic_log=[], logs=[], agent_timings={})


def run_pipeline(doc_a_text: str, doc_b_text: str, doc_a_name: str = "Doc A", doc_b_name: str = "Doc B",
                 settings: dict[str, Any] | None = None, llm: LLMClient | None = None,
                 on_update: Callable[[str, dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """
    Run the whole agent graph. `on_update(node_name, partial_update)` is called after every
    agent finishes (the Streamlit UI uses it for live progress). Returns the final merged state.
    """
    llm = llm or get_llm()
    state = initial_state(doc_a_text, doc_b_text, doc_a_name, doc_b_name, settings)
    final: dict[str, Any] = dict(state)
    run_config = {"configurable": {"llm": llm}, "recursion_limit": 25}
    for mode, chunk in get_graph().stream(state, config=run_config, stream_mode=["updates", "values"]):
        if mode == "updates" and on_update:
            for node_name, update in chunk.items():
                on_update(node_name, update or {})
        elif mode == "values":
            final = chunk
    return final


def mermaid_diagram() -> str:
    """Mermaid source of the workflow (shown in the README and the app sidebar)."""
    return get_graph().get_graph().draw_mermaid()
