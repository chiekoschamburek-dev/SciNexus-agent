"""LangGraph 工作流组装：Supervisor 中枢 + 七个智能体节点 + 路由循环。"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver

from research_assistant.agents import build_agents
from research_assistant.llm import LLMProvider
from research_assistant.state import WorkflowState
from research_assistant.supervisor import finalize_node, route_edge, route_node, supervisor_node

AGENT_NODES = ["scout", "synthesis", "librarian", "research_design", "code_assistant", "writer", "critic"]


def build_graph(llm: LLMProvider | None = None, checkpoint: bool = True):
    agents = build_agents(llm)

    graph = StateGraph(WorkflowState)

    # Supervisor（全局中枢）节点
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("route", route_node)
    graph.add_node("finalize", finalize_node)

    # 七个智能体节点
    for name in AGENT_NODES:
        graph.add_node(name, agents[name].run)

    graph.add_edge(START, "supervisor")

    # supervisor -> 第一个智能体
    graph.add_conditional_edges(
        "supervisor", route_edge, {name: name for name in AGENT_NODES} | {"finalize": "finalize"}
    )

    # 每个智能体完成后回到 route 节点推进计划，再由 route 决定下一个智能体
    for name in AGENT_NODES:
        graph.add_edge(name, "route")
    graph.add_conditional_edges(
        "route", route_edge, {name: name for name in AGENT_NODES} | {"finalize": "finalize"}
    )

    graph.add_edge("finalize", END)

    checkpointer = InMemorySaver() if checkpoint else None
    return graph.compile(checkpointer=checkpointer)
