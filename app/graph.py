"""The LangGraph workflow for SVC-18 (Days 5, 9-11).

    START -> agent -> (tool call?) -> (approval?) -> tools -> agent -> ... -> END

- agent:    invokes the tool-bound LLM with the Day 8 system prompt.
- approval: pauses risky tools listed in NEEDS_APPROVAL until approved.
- tools:    executes registered tools safely with Day 8 security guardrails.
"""
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.nodes import (
    make_agent_node,
    make_approval_node,
    make_tool_node,
    route_after_agent,
    route_after_approval,
)
from app.prompts.system import SYSTEM_PROMPT
from app.state import AgentState
from app.tools import NEEDS_APPROVAL, TOOLS


def build_graph(
    llm: Any = None,
    checkpointer: Any = None,
    tools: Sequence[BaseTool] = TOOLS,
    system_prompt: str = SYSTEM_PROMPT,
):
    """Build and compile the stateful SVC-18 LangGraph workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", make_agent_node(llm=llm, tools=tools, system_prompt=system_prompt))
    graph.add_node("approval", make_approval_node(needs_approval=NEEDS_APPROVAL))
    graph.add_node("tools", make_tool_node(tools=tools))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"approval": "approval", "tools": "tools", "__end__": END},
    )
    graph.add_conditional_edges(
        "approval",
        route_after_approval,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    from dotenv import load_dotenv
    from langchain_core.messages import HumanMessage

    load_dotenv()
    compiled = build_graph()
    config = {"configurable": {"thread_id": "cli"}}
    print("SVC-18 Courier Agent ready. Type a message (Ctrl+C to stop).")
    while True:
        out = compiled.invoke({"messages": [HumanMessage(content=input("> "))]}, config)
        interruptions = out.get("__interrupt__") or ()
        if interruptions:
            request = interruptions[0].value
            print(request.get("message", "Operator approval is required."))
            approved = input("Approve? (y/n) ").strip().lower() == "y"
            out = compiled.invoke(Command(resume={"approved": approved}), config)
            print(out["messages"][-1].content)
            continue
        if out.get("pending_action"):
            print(f"Needs your approval: {out['pending_action']}")
            if input("Approve? (y/n) ").strip().lower() == "y":
                compiled.update_state(config, {"approved": True}, as_node="agent")
                out = compiled.invoke(None, config)
            else:
                compiled.update_state(config, {"pending_action": None, "operator_approval_status": "rejected"})
                print("Okay, cancelled.")
                continue
        print(out["messages"][-1].content)
