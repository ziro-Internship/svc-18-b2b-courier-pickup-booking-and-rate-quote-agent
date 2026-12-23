from langchain_core.messages import HumanMessage

from app.graph import build_graph
from app.llm import OfflineLLM
from langgraph.checkpoint.memory import MemorySaver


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


def test_graph_uses_memory_saver_by_default():
    assert isinstance(build_graph(OfflineLLM()).checkpointer, MemorySaver)


def test_same_thread_preserves_messages_and_shipment_details():
    graph = build_graph(OfflineLLM())
    thread_id = "memory-continuation"

    first_text = (
        "Please quote this parcel.\n"
        "Pickup pincode: 900008\n"
        "Delivery pincode: 900007\n"
        "Weight: 2 kg"
    )
    first = run(graph, thread_id, first_text)
    assert first["shipment_details"] == {
        "pickup_pincode": "900008",
        "delivery_pincode": "900007",
        "actual_weight_kg": 2.0,
    }

    follow_up_text = "Dimensions: 20 x 15 x 10 cm\nCOD required: no"
    continued = run(graph, thread_id, follow_up_text)

    assert continued["shipment_details"]["pickup_pincode"] == "900008"
    assert continued["shipment_details"]["delivery_pincode"] == "900007"
    assert continued["shipment_details"]["actual_weight_kg"] == 2.0
    assert continued["shipment_details"]["length_cm"] == 20.0
    assert continued["shipment_details"]["cod_required"] is False
    human_messages = [
        message.content
        for message in continued["messages"]
        if isinstance(message, HumanMessage)
    ]
    assert human_messages == [first_text, follow_up_text]


def test_different_threads_keep_messages_and_shipment_details_isolated():
    graph = build_graph(OfflineLLM())
    pickup_thread = "memory-pickup-thread"
    delivery_thread = "memory-delivery-thread"
    pickup_text = "Quote this parcel. Pickup pincode: 900008"
    delivery_text = "Quote this parcel. Delivery pincode: 900007"

    pickup = run(graph, pickup_thread, pickup_text)
    delivery = run(graph, delivery_thread, delivery_text)

    assert pickup["shipment_details"] == {"pickup_pincode": "900008"}
    assert delivery["shipment_details"] == {"delivery_pincode": "900007"}
    assert [
        message.content
        for message in pickup["messages"]
        if isinstance(message, HumanMessage)
    ] == [pickup_text]
    assert [
        message.content
        for message in delivery["messages"]
        if isinstance(message, HumanMessage)
    ] == [delivery_text]
