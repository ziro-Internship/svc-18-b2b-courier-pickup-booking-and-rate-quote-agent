"""Offline tests for Day 9 LangGraph wiring and state transitions."""
import json
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from app.nodes import (
    _booking_intent_from_text,
    _collect_shipment_details,
    _extract_details_from_text,
)
import app.tools.booking as booking_module
import app.tools.serviceability as serviceability_module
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
        response = self.responses.pop(0)
        return response(messages) if callable(response) else response


def _call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def _complete_pickup_details(cod_amount, weight=2.0):
    return (
        "Pickup pincode: 900008\n"
        "Delivery pincode: 900008\n"
        f"Weight: {weight} kg\n"
        "Dimensions: 20 x 15 x 10 cm\n"
        f"COD amount: INR {cod_amount}\n"
        "Sender name: Asha\n"
        "Sender phone: 9876543210\n"
        "Pickup address: 12 Industrial Estate\n"
        "Pickup slot: 10:00-13:00"
    )


def _quote_details(cod_amount):
    return (
        "Pickup pincode: 900008\n"
        "Delivery pincode: 900008\n"
        "Weight: 2 kg\n"
        "Dimensions: 20 x 15 x 10 cm\n"
        f"COD amount: INR {cod_amount}"
    )


def _booking_flow_llm(weight, cod_amount):
    rate_call = _call(
        "calc_shipping_rate",
        {
            "weight_kg": weight,
            "length_cm": 20.0,
            "width_cm": 15.0,
            "height_cm": 10.0,
            "zone": "B",
            "is_oda": False,
            "cod_amount": float(cod_amount),
        },
        "day11-rate",
    )
    booking_call = _call(
        "book_pickup",
        {
            "sender_name": "Asha",
            "sender_phone": "9876543210",
            "pickup_address": "12 Industrial Estate",
            "pickup_pincode": "900008",
            "slot_time": "10:00-13:00",
            "chargeable_weight": weight,
            "cod_amount": float(cod_amount),
        },
        "day11-booking",
    )
    return ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                _call("check_pincode_serviceability", {"pincode": "900008"}, "day11-pickup"),
                _call("check_pincode_serviceability", {"pincode": "900008"}, "day11-delivery"),
            ],
        ),
        AIMessage(content="", tool_calls=[rate_call]),
        AIMessage(content="", tool_calls=[booking_call]),
        AIMessage(content="Pickup confirmed."),
    )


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
        "cod_required": False,
        "cod_amount": 0.0,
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


def test_failed_pincode_lookup_blocks_pricing_and_unverified_llm_math(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        serviceability_module,
        "PINCODES_CSV_PATH",
        tmp_path / "missing-pincodes.csv",
    )
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                _call("check_pincode_serviceability", {"pincode": "900008"}, "failed-pickup"),
                _call("check_pincode_serviceability", {"pincode": "900008"}, "failed-delivery"),
                _call(
                    "calc_shipping_rate",
                    {
                        "weight_kg": 2.0,
                        "length_cm": 20.0,
                        "width_cm": 15.0,
                        "height_cm": 10.0,
                        "zone": "B",
                        "is_oda": False,
                        "cod_amount": 1200.0,
                    },
                    "failed-rate",
                ),
            ],
        ),
        AIMessage(content="Estimated shipping charge: INR 1.00."),
    )
    result = build_graph(llm=llm).invoke(
        {
            "messages": [
                HumanMessage(content="I only want a rate quote.\n" + _quote_details(1200))
            ]
        },
        _config("day13-failed-pincode-lookup"),
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]
    blocked_pricing = json.loads(tool_messages[-1].content)
    assert blocked_pricing["status"] == "BLOCKED"
    assert blocked_pricing["error"] == "serviceability_lookup_failed"
    assert result["serviceability_results"]["900008"]["status"] == "ERROR"
    assert result["serviceability_results"]["900008"]["error"] == "serviceability_data_error"
    assert result["pricing_result"] is None
    assert result["workflow_status"] == "error"
    assert "lookup data is invalid or unavailable" in result["messages"][-1].content
    assert "No quote has been calculated" in result["messages"][-1].content
    assert "INR 1.00" not in result["messages"][-1].content
    assert len(llm.invocations) == 1


def test_genuinely_unserviceable_pincode_is_not_a_lookup_error(tmp_path, monkeypatch):
    csv_path = tmp_path / "pincodes.csv"
    csv_path.write_text(
        "pincode,city,state,zone,is_oda,transit_days\n"
        "900008,Hyderabad,Telangana,B,False,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(serviceability_module, "PINCODES_CSV_PATH", csv_path)
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                _call("check_pincode_serviceability", {"pincode": "900008"}, "unserviceable-pickup"),
                _call("check_pincode_serviceability", {"pincode": "900008"}, "unserviceable-delivery"),
                _call(
                    "calc_shipping_rate",
                    {
                        "weight_kg": 2.0,
                        "length_cm": 20.0,
                        "width_cm": 15.0,
                        "height_cm": 10.0,
                        "zone": "B",
                        "is_oda": False,
                        "cod_amount": 1200.0,
                    },
                    "unserviceable-rate",
                ),
            ],
        ),
        AIMessage(content="This response should not be used as a quote."),
    )
    result = build_graph(llm=llm).invoke(
        {
            "messages": [
                HumanMessage(content="I only want a rate quote.\n" + _quote_details(1200))
            ]
        },
        _config("day13-genuinely-unserviceable-pincode"),
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]
    blocked_pricing = json.loads(tool_messages[-1].content)
    assert blocked_pricing["status"] == "BLOCKED"
    assert blocked_pricing["error"] == "unserviceable_pincode"
    assert result["serviceability_results"]["900008"]["serviceable"] is False
    assert "status" not in result["serviceability_results"]["900008"]
    assert result["pricing_result"] is None
    assert result["workflow_status"] == "unserviceable"
    assert "This response should not be used as a quote." not in result["messages"][-1].content


def test_slot_database_failure_returns_customer_safe_graph_error(tmp_path, monkeypatch):
    invalid_db_path = tmp_path / "not-a-database-file"
    invalid_db_path.mkdir()
    monkeypatch.setattr(booking_module, "DB_PATH", invalid_db_path)
    llm = ScriptedLLM(AIMessage(content="This response should not be used."))
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please book a pickup.\n"
                        + _complete_pickup_details(1200).rsplit(
                            "\nPickup slot:", 1
                        )[0]
                    )
                )
            ]
        },
        _config("day13-slot-database-failure"),
    )

    assert result["workflow_status"] == "error"
    assert "couldn't check pickup slot availability" in result["messages"][-1].content
    assert str(invalid_db_path) not in result["messages"][-1].content
    assert not llm.invocations


def test_quote_only_request_still_calculates_shipping_price(tmp_path, monkeypatch):
    db_path = tmp_path / "quote-only.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    serviceability_calls = [
        _call("check_pincode_serviceability", {"pincode": "900008"}, "quote-pickup-check"),
        _call("check_pincode_serviceability", {"pincode": "900008"}, "quote-delivery-check"),
    ]
    rate_call = _call(
        "calc_shipping_rate",
        {
            "weight_kg": 2.0,
            "length_cm": 20.0,
            "width_cm": 15.0,
            "height_cm": 10.0,
            "zone": "B",
            "is_oda": False,
            "cod_amount": 1200.0,
        },
        "quote-only-rate",
    )
    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=serviceability_calls),
        AIMessage(content="", tool_calls=[rate_call]),
        AIMessage(content="Your rate quote is ready."),
    )
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I only want a rate quote.\n" + _quote_details(1200)
                )
            ]
        },
        _config("day9-quote-only"),
    )

    assert result["booking_requested"] is False
    assert result["pricing_result"]["total_inr"] > 0
    assert "Verified quote returned by calc_shipping_rate" in result["messages"][-1].content
    displayed_quote = json.loads(result["messages"][-1].content.split("\n", 1)[1])
    assert displayed_quote["total_inr"] == result["pricing_result"]["total_inr"]
    assert not any(
        isinstance(message, ToolMessage) and message.name == "book_pickup"
        for message in result["messages"]
    )


def test_unverified_llm_quote_and_rate_card_lookup_are_not_presented_as_quotes():
    request = HumanMessage(
        content="I only want a rate quote.\n" + _quote_details(1200)
    )
    scripted_replies = (
        (AIMessage(content="Your verified quote is INR 123.45."),),
        (
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "search_rate_card",
                        {"zone": "B", "weight_kg": 2.0},
                        "rate-card-only",
                    )
                ],
            ),
            AIMessage(content="Your verified quote is INR 123.45."),
        ),
    )

    for index, responses in enumerate(scripted_replies):
        graph = build_graph(llm=ScriptedLLM(*responses))
        result = graph.invoke(
            {"messages": [request]},
            _config(f"day11-unverified-quote-{index}"),
        )
        assert result.get("pricing_result") is None
        assert "No quote has been calculated" in result["messages"][-1].content
        assert "123.45" not in result["messages"][-1].content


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
    assert approved["operator_approval_status"] == "not_required"
    sent = next(message for message in approved["messages"] if isinstance(message, ToolMessage))
    assert "(demo) message to Asha: Ready" in sent.content
    assert len(llm.invocations) == 2


def test_missing_details_are_requested_and_not_invented():
    llm = ScriptedLLM(
        AIMessage(content="This response must not be used while details are missing.")
    )
    graph = build_graph(llm=llm)
    config = _config("day9-missing-details")

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please quote and book this parcel.\n"
                        "Pickup pincode: 900008\n"
                        "Delivery pincode: 900008\n"
                        "Weight: 2 kg"
                    )
                )
            ]
        },
        config,
    )

    assert result["workflow_status"] == "collecting_details"
    assert result["shipment_details"] == {
        "pickup_pincode": "900008",
        "delivery_pincode": "900008",
        "actual_weight_kg": 2.0,
    }
    assert {"length_cm", "width_cm", "height_cm", "cod_required", "sender_name"} <= set(
        result["missing_fields"]
    )
    assert "dimensions" in result["messages"][-1].content
    assert "COD" in result["messages"][-1].content
    assert len(llm.invocations) == 0

    completed = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Dimensions: 20 x 15 x 10 cm\n"
                        "COD required: no\n"
                        "Sender name: Asha\n"
                        "Sender phone: 9876543210\n"
                        "Pickup address: 12 Industrial Estate\n"
                        "Pickup slot: 10:00-13:00"
                    )
                )
            ]
        },
        config,
    )
    assert completed["missing_fields"] == []
    assert completed["shipment_details"]["length_cm"] == 20.0
    assert completed["shipment_details"]["cod_required"] is False
    assert completed["shipment_details"]["cod_amount"] == 0.0
    assert len(llm.invocations) == 1


def test_booking_intent_updates_from_latest_explicit_user_message(tmp_path, monkeypatch):
    db_path = tmp_path / "booking-intent-updates.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = ScriptedLLM(AIMessage(content="I will keep this as a quote only."))
    graph = build_graph(llm=llm)
    config = _config("day9-booking-intent-updates")

    requested = graph.invoke(
        {"messages": [HumanMessage(content="Please book this pickup.")]},
        config,
    )
    assert requested["booking_requested"] is True

    follow_up = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Pickup pincode: 900008\n"
                        "Delivery pincode: 900008\n"
                        "Weight: 2 kg\n"
                        "Dimensions: 20 x 15 x 10 cm\n"
                        "COD required: no"
                    )
                )
            ]
        },
        config,
    )
    assert follow_up["booking_requested"] is True
    assert {"sender_name", "sender_phone", "pickup_address", "pickup_slot"} <= set(
        follow_up["missing_fields"]
    )

    refused = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Please quote this parcel, but do not book it.")
            ]
        },
        config,
    )
    assert refused["booking_requested"] is False
    assert refused["missing_fields"] == []


def test_booking_intent_recognizes_explicit_refusals_and_requests():
    assert _booking_intent_from_text("Don't book it.") is False
    assert _booking_intent_from_text("No booking.") is False
    assert _booking_intent_from_text("Quote only.") is False
    assert _booking_intent_from_text("Please book this pickup.") is True


def test_later_booking_request_overrides_quote_only(tmp_path, monkeypatch):
    db_path = tmp_path / "quote-then-book.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = ScriptedLLM(
        AIMessage(content="I will prepare a rate quote."),
        AIMessage(content="Please provide booking contact details."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-quote-then-book")

    quote_only = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I only want a rate quote.\n" + _quote_details(1200)
                )
            ]
        },
        config,
    )
    assert quote_only["booking_requested"] is False

    booking = graph.invoke(
        {"messages": [HumanMessage(content="Please book this pickup.")]},
        config,
    )
    assert booking["booking_requested"] is True
    assert {"sender_name", "sender_phone", "pickup_address", "pickup_slot"} <= set(
        booking["missing_fields"]
    )


def test_refused_booking_is_blocked_by_graph_prerequisite_check(tmp_path, monkeypatch):
    db_path = tmp_path / "refused-booking.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    booking_call = _call(
        "book_pickup",
        {
            "sender_name": "Asha",
            "sender_phone": "9876543210",
            "pickup_address": "12 Industrial Estate",
            "pickup_pincode": "900008",
            "slot_time": "10:00-13:00",
            "chargeable_weight": 2.0,
            "cod_amount": 1200.0,
        },
        "refused-booking-call",
    )
    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=[booking_call]),
        AIMessage(content="I will not book the pickup."),
    )
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please quote this parcel, but do not book it.\n"
                    + _complete_pickup_details(1200)
                )
            ]
        },
        _config("day9-refused-booking"),
    )

    assert result["booking_requested"] is False
    assert result["booking_result"]["status"] == "BLOCKED"
    assert result["booking_result"]["error"] == "booking_not_requested"
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0


def test_sender_fields_are_extracted_from_separate_lines():
    extracted = _extract_details_from_text(
        "Sender name: Test Sender\n"
        "Sender phone: 9000000000\n"
        "Pickup address: 1 Test Road\n"
        "Pickup slot: 10:00-13:00"
    )

    assert extracted == {
        "sender_name": "Test Sender",
        "sender_phone": "9000000000",
        "pickup_address": "1 Test Road",
        "pickup_slot": "10:00-13:00",
    }


def test_sender_fields_are_extracted_from_one_sentence():
    extracted = _extract_details_from_text(
        "Sender name: Test Sender. Sender phone: 9000000000. "
        "Pickup address: 1 Test Road. Requested pickup slot: 10:00-13:00."
    )

    assert extracted == {
        "sender_name": "Test Sender",
        "sender_phone": "9000000000",
        "pickup_address": "1 Test Road",
        "pickup_slot": "10:00-13:00",
    }


def test_sender_fields_stop_at_labels_separated_by_commas():
    extracted = _extract_details_from_text(
        "Sender name: Test Sender, Sender phone: 9000000000, "
        "Pickup address: 1 Test Road, Pune, Pickup slot: 10:00-13:00"
    )

    assert extracted == {
        "sender_name": "Test Sender",
        "sender_phone": "9000000000",
        "pickup_address": "1 Test Road, Pune",
        "pickup_slot": "10:00-13:00",
    }


def test_missing_sender_fields_can_be_supplied_in_a_later_turn():
    llm = ScriptedLLM(AIMessage(content="Details received."))
    graph = build_graph(llm=llm)
    config = _config("day9-sender-fields-later-turn")

    first = (
        "Please book this parcel.\n"
        "Pickup pincode: 900008\n"
        "Delivery pincode: 900008\n"
        "Weight: 2 kg\n"
        "Dimensions: 20 x 15 x 10 cm\n"
        "COD amount: INR 1200\n"
        "Sender name: Test Sender"
    )
    initial = graph.invoke(
        {"messages": [HumanMessage(content=first)]},
        config,
    )
    assert initial["missing_fields"] == [
        "sender_phone",
        "pickup_address",
        "pickup_slot",
    ]
    assert len(llm.invocations) == 0

    completed = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Sender phone: 9000000000. Pickup address: 1 Test Road. "
                        "Requested pickup slot: 10:00-13:00."
                    )
                )
            ]
        },
        config,
    )

    assert completed["missing_fields"] == []
    assert completed["shipment_details"]["sender_name"] == "Test Sender"
    assert completed["shipment_details"]["sender_phone"] == "9000000000"
    assert completed["shipment_details"]["pickup_address"] == "1 Test Road"
    assert completed["shipment_details"]["pickup_slot"] == "10:00-13:00"
    assert len(llm.invocations) == 1


def test_invalid_sender_phone_is_rejected_and_pickup_slot_is_kept():
    llm = ScriptedLLM(AIMessage(content="This should not run while the phone is invalid."))
    graph = build_graph(llm=llm)
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please book this parcel.\n"
                        "Pickup pincode: 900008\n"
                        "Delivery pincode: 900008\n"
                        "Weight: 2 kg\n"
                        "Dimensions: 20 x 15 x 10 cm\n"
                        "COD amount: INR 1200\n"
                        "Sender name: Test Sender\n"
                        "Sender phone: 12345\n"
                        "Pickup address: 1 Test Road\n"
                        "Pickup slot: 10:00-13:00"
                    )
                )
            ]
        },
        _config("day9-invalid-sender-phone"),
    )

    assert "sender_phone" not in result["shipment_details"]
    assert result["shipment_details"]["pickup_slot"] == "10:00-13:00"
    assert result["missing_fields"] == ["sender_phone"]
    assert len(llm.invocations) == 0


def test_available_pickup_slot_is_accepted_from_booking_data(tmp_path, monkeypatch):
    db_path = tmp_path / "available-slot.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = ScriptedLLM(AIMessage(content="Details received."))
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please book this parcel.\n" + _complete_pickup_details(1200)
                )
            ]
        },
        _config("day9-valid-pickup-slot"),
    )

    assert result["missing_fields"] == []
    assert result["shipment_details"]["pickup_slot"] == "10:00-13:00"
    assert len(llm.invocations) == 1


def test_unknown_pickup_slot_is_rejected_with_available_options(tmp_path, monkeypatch):
    db_path = tmp_path / "unknown-slot.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = ScriptedLLM(AIMessage(content="This should not run with an invalid slot."))
    graph = build_graph(llm=llm)
    request = _complete_pickup_details(1200).replace(
        "Pickup slot: 10:00-13:00",
        "Pickup slot: 19:00-21:00",
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Please book this parcel.\n" + request)]},
        _config("day9-invalid-pickup-slot"),
    )

    assert "pickup_slot" not in result["shipment_details"]
    assert result["missing_fields"] == ["pickup_slot"]
    assert "10:00-13:00" in result["messages"][-1].content
    assert "14:00-18:00" in result["messages"][-1].content
    assert len(llm.invocations) == 0


def test_full_pickup_slot_is_rejected_with_remaining_options(tmp_path, monkeypatch):
    db_path = tmp_path / "full-slot.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    with sqlite3.connect(str(db_path)) as connection:
        connection.execute(
            "UPDATE pickup_slots SET booked_count = capacity WHERE slot_time = ?",
            ("10:00-13:00",),
        )
    llm = ScriptedLLM(AIMessage(content="This should not run with a full slot."))
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please book this parcel.\n" + _complete_pickup_details(1200)
                )
            ]
        },
        _config("day9-full-pickup-slot"),
    )

    assert "pickup_slot" not in result["shipment_details"]
    assert result["missing_fields"] == ["pickup_slot"]
    assert "14:00-18:00" in result["messages"][-1].content
    assert "10:00-13:00" not in result["messages"][-1].content
    assert len(llm.invocations) == 0


def test_unavailable_pickup_slot_can_be_corrected_in_a_later_turn(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "corrected-slot.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = ScriptedLLM(
        AIMessage(content="Details received."),
        AIMessage(content="Updated slot received."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-corrected-pickup-slot")

    graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please book this parcel.\n" + _complete_pickup_details(1200)
                )
            ]
        },
        config,
    )
    with sqlite3.connect(str(db_path)) as connection:
        connection.execute(
            "UPDATE pickup_slots SET booked_count = capacity WHERE slot_time = ?",
            ("10:00-13:00",),
        )

    corrected = graph.invoke(
        {"messages": [HumanMessage(content="Pickup slot: 14:00-18:00")]},
        config,
    )

    assert corrected["missing_fields"] == []
    assert corrected["shipment_details"]["pickup_slot"] == "14:00-18:00"
    assert corrected["shipment_details"]["sender_name"] == "Asha"
    assert len(llm.invocations) == 2


def test_graph_blocks_rate_when_serviceability_has_not_been_checked():
    rate_call = _call(
        "calc_shipping_rate",
        {
            "weight_kg": 2.0,
            "length_cm": 20.0,
            "width_cm": 15.0,
            "height_cm": 10.0,
            "zone": "B",
            "is_oda": False,
            "cod_amount": 1200.0,
        },
        "rate-without-check",
    )
    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=[rate_call]),
        AIMessage(content="I must check serviceability first."),
    )

    result = build_graph(llm=llm).invoke(
        {
            "messages": [
                HumanMessage(content="Quote this parcel.\n" + _complete_pickup_details(1200))
            ]
        },
        _config("day9-serviceability-required"),
    )

    tool_message = next(
        message for message in result["messages"] if isinstance(message, ToolMessage)
    )
    assert json.loads(tool_message.content)["error"] == "serviceability_required"
    assert result["pricing_result"] is None


def test_invalid_pincode_correction_is_not_replaced_by_stale_value():
    llm = ScriptedLLM(AIMessage(content="Details received."))
    graph = build_graph(llm=llm)
    config = _config("day9-invalid-correction")

    graph.invoke(
        {
            "messages": [
                HumanMessage(content="Quote this parcel.\n" + _complete_pickup_details(1200))
            ]
        },
        config,
    )
    corrected = graph.invoke(
        {"messages": [HumanMessage(content="Pickup pincode: 12345")]},
        config,
    )

    assert "pickup_pincode" not in corrected["shipment_details"]
    assert "pickup_pincode" in corrected["missing_fields"]
    assert "pickup pincode" in corrected["messages"][-1].content
    assert len(llm.invocations) == 1


def test_explicit_notification_after_booking_uses_valid_template_parameters(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "day9-bookings.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    serviceability_calls = [
        _call("check_pincode_serviceability", {"pincode": "900008"}, "pickup-check"),
        _call("check_pincode_serviceability", {"pincode": "900008"}, "delivery-check"),
    ]
    rate_call = _call(
        "calc_shipping_rate",
        {
            "weight_kg": 2.0,
            "length_cm": 20.0,
            "width_cm": 15.0,
            "height_cm": 10.0,
            "zone": "B",
            "is_oda": False,
            "cod_amount": 1200.0,
        },
        "rate-check",
    )
    booking_call = _call(
        "book_pickup",
        {
            "sender_name": "Asha",
            "sender_phone": "9876543210",
            "pickup_address": "12 Industrial Estate",
            "pickup_pincode": "900008",
            "slot_time": "10:00-13:00",
            "chargeable_weight": 2.0,
            "cod_amount": 1200.0,
        },
        "booking-1",
    )

    def make_confirmation_call(messages):
        booking_tool_message = next(
            message
            for message in reversed(messages)
            if isinstance(message, ToolMessage) and message.name == "book_pickup"
        )
        booking = json.loads(booking_tool_message.content)
        return AIMessage(
            content="",
            tool_calls=[
                _call(
                    "send_whatsapp_template",
                    {
                        "recipient_phone": "9876543210",
                        "template_name": "booking_confirmation",
                        "parameters": {
                            "customer_name": "Asha",
                            "booking_id": booking["booking_id"],
                            "awb": booking["awb"],
                            "slot": booking["slot"],
                        },
                    },
                    "whatsapp-1",
                )
            ],
        )

    llm = ScriptedLLM(
        AIMessage(content="", tool_calls=serviceability_calls),
        AIMessage(content="", tool_calls=[rate_call]),
        AIMessage(content="", tool_calls=[booking_call]),
        make_confirmation_call,
        AIMessage(content="Pickup confirmed and the template notification was queued."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-booking-approval")

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please quote and book a courier pickup. "
                        "After booking, send a WhatsApp confirmation notification.\n"
                    )
                    + _complete_pickup_details(1200)
                )
            ]
        },
        config,
    )

    assert result["missing_fields"] == []
    assert result["shipment_details"]["pickup_pincode"] == "900008"
    assert result["shipment_details"]["delivery_pincode"] == "900008"
    assert result["shipment_details"]["actual_weight_kg"] == 2.0
    assert (
        result["shipment_details"]["length_cm"],
        result["shipment_details"]["width_cm"],
        result["shipment_details"]["height_cm"],
    ) == (20.0, 15.0, 10.0)
    assert result["shipment_details"]["cod_required"] is True
    assert result["shipment_details"]["cod_amount"] == 1200.0
    assert result["serviceability_results"]["900008"]["serviceable"] is True
    assert result["pricing_result"]["total_inr"] > 0
    assert result["booking_result"]["status"] == "CONFIRMED"
    assert result["whatsapp_result"]["status"] == "SUCCESS"
    assert result["whatsapp_result"]["provider"] == "mock"
    called_tools = [
        message.name
        for messages in llm.invocations
        for message in messages
        if isinstance(message, ToolMessage)
    ]
    assert {
        "check_pincode_serviceability",
        "calc_shipping_rate",
        "book_pickup",
        "send_whatsapp_template",
    } <= set(called_tools)
    assert result["messages"][-1].content.startswith("Pickup confirmed")
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1


def test_booking_without_notification_request_does_not_call_whatsapp(tmp_path, monkeypatch):
    db_path = tmp_path / "day15-booking-without-whatsapp.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = _booking_flow_llm(2.0, 1200)
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please quote and book a courier pickup.\n"
                    + _complete_pickup_details(1200)
                )
            ]
        },
        _config("day15-booking-no-notification"),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert "Only call `send_whatsapp_template` when the user explicitly requests" in SYSTEM_PROMPT
    assert not any(message.name == "send_whatsapp_template" for message in tool_messages)
    assert result["booking_result"]["status"] == "CONFIRMED"
    assert result["workflow_status"] == "booked"


def test_invalid_whatsapp_parameters_do_not_retry_or_unbook_pickup(tmp_path, monkeypatch):
    db_path = tmp_path / "day15-invalid-whatsapp.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    llm = _booking_flow_llm(2.0, 1200)

    def invalid_notification(messages):
        booking_message = next(
            message
            for message in reversed(messages)
            if isinstance(message, ToolMessage) and message.name == "book_pickup"
        )
        booking = json.loads(booking_message.content)
        return AIMessage(
            content="",
            tool_calls=[
                _call(
                    "send_whatsapp_template",
                    {
                        "recipient_phone": "9876543210",
                        "template_name": "booking_confirmation",
                        "parameters": {
                            "customer_name": "Incorrect name",
                            "booking_id": booking["booking_id"],
                            "awb": booking["awb"],
                            "slot": booking["slot"],
                        },
                    },
                    "whatsapp-invalid",
                )
            ],
        )

    llm.responses[-1] = invalid_notification
    llm.responses.append(
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "send_whatsapp_template",
                    {
                        "recipient_phone": "9876543210",
                        "template_name": "booking_confirmation",
                        "parameters": {
                            "customer_name": "Asha",
                            "booking_id": 1,
                            "awb": "synthetic-awb",
                            "slot": "10:00-13:00",
                        },
                    },
                    "whatsapp-retry",
                )
            ],
        )
    )
    graph = build_graph(llm=llm)

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please quote and book a courier pickup, then send a WhatsApp "
                        "confirmation notification.\n"
                        + _complete_pickup_details(1200)
                    )
                )
            ]
        },
        _config("day15-invalid-whatsapp-no-retry"),
    )

    whatsapp_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "send_whatsapp_template"
    ]
    blocked = json.loads(whatsapp_messages[0].content)
    assert len(whatsapp_messages) == 1
    assert blocked["status"] == "BLOCKED"
    assert blocked["error"] == "template_details_mismatch"
    assert len(llm.invocations) == 4
    assert len(llm.responses) == 1
    assert result["booking_result"]["status"] == "CONFIRMED"
    assert result["workflow_status"] == "booked"
    assert result["whatsapp_result"]["status"] == "BLOCKED"
    assert "no notification was sent" in result["messages"][-1].content.lower()
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1


def test_high_cod_booking_waits_for_trusted_approval_and_resumes(tmp_path, monkeypatch):
    db_path = tmp_path / "day9-high-cod.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    rate_call = _call(
        "calc_shipping_rate",
        {
            "weight_kg": 2.0,
            "length_cm": 20.0,
            "width_cm": 15.0,
            "height_cm": 10.0,
            "zone": "B",
            "is_oda": False,
            "cod_amount": 60000.0,
        },
        "rate-high-cod",
    )
    booking_call = _call(
        "book_pickup",
        {
            "sender_name": "Asha",
            "sender_phone": "9876543210",
            "pickup_address": "12 Industrial Estate",
            "pickup_pincode": "900008",
            "slot_time": "10:00-13:00",
            "chargeable_weight": 2.0,
            "cod_amount": 60000.0,
        },
        "booking-high-cod",
    )
    llm = ScriptedLLM(
        AIMessage(
            content="",
            tool_calls=[
                _call("check_pincode_serviceability", {"pincode": "900008"}, "pickup-high"),
                _call("check_pincode_serviceability", {"pincode": "900008"}, "delivery-high"),
            ],
        ),
        AIMessage(content="", tool_calls=[rate_call]),
        AIMessage(content="", tool_calls=[booking_call]),
        AIMessage(content="Operator approval is required before booking."),
        AIMessage(content="The approved pickup is confirmed."),
    )
    graph = build_graph(llm=llm)
    config = _config("day9-high-cod-approval")

    waiting = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Please quote and book a courier pickup.\n"
                    + _complete_pickup_details(60000)
                )
            ]
        },
        config,
    )

    interruption = waiting["__interrupt__"][0].value
    assert interruption["type"] == "booking_approval"
    assert interruption["pending_action"]["name"] == "book_pickup"
    assert any("COD amount" in reason for reason in interruption["reasons"])
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0

    approved = graph.invoke(Command(resume={"approved": True}), config)

    assert approved["booking_result"]["status"] == "CONFIRMED"
    assert approved.get("pending_action") is None
    assert approved["operator_approval_status"] == "not_required"
    assert approved["workflow_status"] == "booked"
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1


def test_heavy_cargo_threshold_boundary_and_combined_approval(tmp_path, monkeypatch):
    for weight, cod_amount, should_interrupt in (
        (50.0, 0, False),
        (50.1, 0, True),
        (50.1, 60000, True),
    ):
        db_path = tmp_path / f"day11-{weight}-{cod_amount}.db"
        init_db(db_path)
        monkeypatch.setattr(booking_module, "DB_PATH", db_path)
        llm = _booking_flow_llm(weight, cod_amount)
        graph = build_graph(llm=llm)
        config = _config(f"day11-weight-{weight}-cod-{cod_amount}")
        waiting = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Please quote and book a courier pickup.\n"
                            + _complete_pickup_details(cod_amount, weight)
                        )
                    )
                ]
            },
            config,
        )

        if should_interrupt:
            interruption = waiting["__interrupt__"][0].value
            assert interruption["type"] == "booking_approval"
            assert any("weight" in reason for reason in interruption["reasons"])
            if cod_amount > 50000:
                assert any("COD amount" in reason for reason in interruption["reasons"])
            with sqlite3.connect(str(db_path)) as connection:
                assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
            result = graph.invoke(Command(resume={"approved": True}), config)
        else:
            assert not waiting.get("__interrupt__")
            result = waiting

        assert result["booking_result"]["status"] == "CONFIRMED"
        with sqlite3.connect(str(db_path)) as connection:
            assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1


def test_rejected_booking_interrupt_never_writes_or_consumes_capacity(tmp_path, monkeypatch):
    db_path = tmp_path / "day11-rejected.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    graph = build_graph(llm=_booking_flow_llm(50.1, 60000))
    config = _config("day11-rejected-booking")
    waiting = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Please quote and book a courier pickup.\n"
                        + _complete_pickup_details(60000, 50.1)
                    )
                )
            ]
        },
        config,
    )
    assert waiting["__interrupt__"]

    rejected = graph.invoke(Command(resume={"approved": False}), config)

    assert rejected["booking_result"]["status"] == "REJECTED"
    assert rejected["operator_approval_status"] == "rejected"
    assert rejected["workflow_status"] == "rejected"
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
        assert connection.execute(
            "SELECT booked_count FROM pickup_slots WHERE slot_time = ?",
            ("10:00-13:00",),
        ).fetchone()[0] == 0


def test_tool_and_llm_errors_are_handled_without_leaking_tool_exception(caplog):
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
            raise RuntimeError("API key not valid. Please pass a valid API key.")

    failing_llm = FailingLLM()
    with caplog.at_level("ERROR", logger="app.nodes"):
        failed = build_graph(llm=failing_llm).invoke(
            {"messages": [HumanMessage(content="Hello")]},
            _config("day9-llm-error"),
        )
    assert failed["workflow_status"] == "error"
    assert "unexpected error" in failed["messages"][-1].content
    assert failing_llm.tools
    assert failing_llm.message_count == 2
    error_logs = [record for record in caplog.records if record.name == "app.nodes"]
    assert len(error_logs) == 1
    assert "Bound chat model invocation failed" in error_logs[0].getMessage()
    assert error_logs[0].exc_info is not None
    assert "API key not valid" in caplog.text
    assert "Hello" not in error_logs[0].getMessage()

def test_courier_rate_phrases_activate_quote_workflow():
    phrases = [
        "What is the courier rate for 2 kg to Delhi?",
        "What is the courier price to Delhi?",
        "What is the courier cost to Delhi?",
        "What are the courier charges to Delhi?",
        "Please quote a shipment.",
        "What is the shipping rate?",
        "Give me a rate estimate.",
    ]
    for message in phrases:
        details, missing, booking_requested, shipment_active = (
            _collect_shipment_details({
                "messages": [HumanMessage(content=message)]
            })
        )
        assert shipment_active is True, message
        assert missing, message
        assert booking_requested is False, message


def test_extracts_weight_from_natural_parcel_phrase():
    extracted = _extract_details_from_text("I need a rate quote for a 2 kg parcel.")
    assert extracted["actual_weight_kg"] == 2.0