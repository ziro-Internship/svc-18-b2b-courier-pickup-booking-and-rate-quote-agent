"""Offline tests for Day 9 LangGraph wiring and state transitions."""
import json
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import app.tools.booking as booking_module
from app.graph import build_graph
from app.prompts.system import SYSTEM_PROMPT
from app.tools import TOOLS
from app.tools.booking import init_db


class ScriptedLLM:
    """Return fixed responses so graph behavior can be tested without an API."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.invocations = []
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        if not self.responses:
            return AIMessage(content="Operation complete.")
        return self.responses.pop(0)


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def test_plain_conversation_ends_without_tools_and_uses_system_prompt():
    llm = ScriptedLLM(AIMessage(content="Hello!"))
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {"messages": [HumanMessage(content="Hello")]},
        _config("day9-plain"),
    )

    assert result["messages"][-1].content == "Hello!"
    assert result["workflow_status"] == "completed"
    assert isinstance(llm.invocations[0][0], SystemMessage)
    assert llm.invocations[0][0].content == SYSTEM_PROMPT
    assert [tool.name for tool in llm.bound_tools] == [tool.name for tool in TOOLS]


def test_agent_tools_agent_cycle_executes_tool_and_returns_to_agent():
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[_call("lookup_record", {"query": "Hyderabad"}, "lookup-1")],
        ),
        AIMessage(content="I found the matching records."),
    )
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {"messages": [HumanMessage(content="Find Hyderabad")]},
        _config("day9-tool-cycle"),
    )

    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "lookup-1"
    assert "Hyderabad" in tool_messages[0].content
    assert result["messages"][-1].content == "I found the matching records."
    assert len(llm.invocations) == 2
    assert result["workflow_status"] == "completed"


def test_multiple_tool_calls_preserve_serviceability_before_pricing():
    calls = [
        _call("check_pincode_serviceability", {"pincode": "900008"}, "pickup-check"),
        _call("check_pincode_serviceability", {"pincode": "900008"}, "delivery-check"),
        _call(
            "calc_shipping_rate",
            {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
            "rate-check",
        ),
    ]
    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=calls),
        AIMessage(content="Quote ready."),
    )
    graph = build_graph(llm=llm)
    shipment_details = {
        "pickup_pincode": "900008",
        "delivery_pincode": "900008",
        "actual_weight_kg": 2.0,
        "length_cm": 20.0,
        "width_cm": 15.0,
        "height_cm": 10.0,
    }

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="Check serviceability and quote")],
            "shipment_details": shipment_details,
        },
        _config("day9-multiple-tools"),
    )

    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in tool_messages] == [
        "pickup-check",
        "delivery-check",
        "rate-check",
    ]
    assert set(result["serviceability_results"]) == {"900008"}
    assert result["serviceability_results"]["900008"]["serviceable"] is True
    assert result["pricing_result"]["total_inr"] == 150.57
    assert result["workflow_status"] == "quoted"


def test_send_message_waits_for_trusted_operator_approval():
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[_call("send_message", {"to": "Asha", "text": "Ready"}, "send-1")],
        ),
        AIMessage(content="The message was sent."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-send-approval")

    waiting = graph.invoke(
        {"messages": [HumanMessage(content="Send Asha: Ready")]},
        config,
    )

    assert waiting["pending_action"]["name"] == "send_message"
    assert len(llm.invocations) == 1
    assert not any(isinstance(message, ToolMessage) for message in waiting["messages"])

    graph.update_state(config, {"approved": True}, as_node="agent")
    approved = graph.invoke(None, config)

    assert approved.get("pending_action") is None
    sent = next(message for message in approved["messages"] if isinstance(message, ToolMessage))
    assert "(demo) message to Asha: Ready" in sent.content
    assert len(llm.invocations) == 2


def test_guarded_booking_resumes_only_after_operator_approval(tmp_path, monkeypatch):
    db_path = tmp_path / "day9-bookings.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    booking_call = _call(
        "book_pickup",
        {
            "sender_name": "Asha",
            "sender_phone": "9876543210",
            "pickup_address": "12 Industrial Estate",
            "pickup_pincode": "500081",
            "slot_time": "10:00-13:00",
            "chargeable_weight": 2.0,
            "cod_amount": 60000.0,
        },
        "booking-1",
    )
    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=[booking_call]),
        AIMessage(content="This booking requires operator approval."),
        AIMessage(content="Booking confirmed."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-booking-approval")

    waiting = graph.invoke(
        {"messages": [HumanMessage(content="Book this pickup")]},
        config,
    )

    assert waiting["booking_result"]["status"] == "APPROVAL_REQUIRED"
    assert waiting["pending_action"]["name"] == booking_call["name"]
    assert waiting["pending_action"]["args"] == booking_call["args"]
    assert waiting["pending_action"]["id"] == booking_call["id"]
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0

    graph.update_state(config, {"approved": True}, as_node="agent")
    approved = graph.invoke(None, config)

    assert approved["booking_result"]["status"] == "CONFIRMED"
    assert approved.get("pending_action") is None
    assert approved["operator_approval_status"] == "not_required"
    assert approved["workflow_status"] == "booked"
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1


def test_tool_and_llm_errors_are_handled_without_leaking_tool_exception():
    @tool
    def explode(value: str) -> str:
        """Raise an exception to exercise safe tool-error handling."""
        raise RuntimeError(f"private internal failure: {value}")

    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[_call("explode", {"value": "test"}, "explode-1")],
        ),
        AIMessage(content="I could not complete that operation."),
    )
    graph = build_graph(llm=llm, tools=[explode])

    result = graph.invoke(
        {"messages": [HumanMessage(content="Run the tool")]},
        _config("day9-tool-error"),
    )

    tool_message = next(
        message for message in result["messages"] if isinstance(message, ToolMessage)
    )
    safe_result = json.loads(tool_message.content)
    assert safe_result["error"] == "tool_execution_error"
    assert "private internal failure" not in tool_message.content
    assert result["workflow_status"] == "error"

    class FailingLLM:
        def bind_tools(self, tools):
            self.tools = tools
            return self

        def invoke(self, messages):
            self.message_count = len(messages)
            raise RuntimeError("model unavailable")

    failing_llm = FailingLLM()
    failed = build_graph(llm=failing_llm).invoke(
        {"messages": [HumanMessage(content="Hello")]},
        _config("day9-llm-error"),
    )
    assert failed["workflow_status"] == "error"
    assert "unexpected error" in failed["messages"][-1].content
    assert failing_llm.tools
    assert failing_llm.message_count == 2
