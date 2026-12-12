from langchain_core.messages import HumanMessage

from app.graph import build_graph
from app.llm import OfflineLLM


def run(graph, thread, text):
    return graph.invoke({"messages": [HumanMessage(content=text)]}, {"configurable": {"thread_id": thread}})


def test_lookup_runs_end_to_end():
    out = run(build_graph(OfflineLLM()), "t1", "find Hyderabad")
    assert "Here is what I found" in out["messages"][-1].content
    assert not out.get("pending_action")


def test_risky_tool_waits_for_approval():
    graph = build_graph(OfflineLLM())
    out = run(graph, "t2", "send Ravi: your order is ready")
    assert out["pending_action"]["name"] == "send_message"

    config = {"configurable": {"thread_id": "t2"}}
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    assert not out.get("pending_action")
    assert "(demo) message to Ravi" in out["messages"][-1].content


def test_plain_question_gets_an_answer():
    out = run(build_graph(OfflineLLM()), "t3", "hello")
    assert out["messages"][-1].content
