"""Offline unit tests for Day 8: system prompt, Pydantic schemas, binding, and guardrails."""
import json
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError
import pytest

import app.tools.booking as booking_module
from app.llm_agent import (
    ToolExecutionContext,
    bind_courier_tools,
    execute_tool_call_safely,
    get_tool_map,
    run_tool_calling_loop,
    validate_tool_call_args,
)
from app.prompts.schemas import (
    COD_APPROVAL_THRESHOLD_INR,
    HEAVY_CARGO_APPROVAL_THRESHOLD_KG,
    ShipmentDetails,
    ShipmentExtractionResult,
    build_extraction_result,
    compute_missing_fields,
    evaluate_approval_requirements,
)
from app.prompts.system import SYSTEM_PROMPT, build_chat_prompt
from app.tools import TOOLS
from app.tools.booking import init_db


# ---------------------------------------------------------------------------
# System prompt tests
# ---------------------------------------------------------------------------


def test_system_prompt_contains_required_rules():
    assert isinstance(SYSTEM_PROMPT, str)
    assert len(SYSTEM_PROMPT.strip()) > 200
    assert "NEVER calculate shipping rates" in SYSTEM_PROMPT
    assert "NEVER calculate volumetric weight" in SYSTEM_PROMPT
    assert "GST" in SYSTEM_PROMPT
    assert "check_pincode_serviceability" in SYSTEM_PROMPT
    assert "calc_shipping_rate" in SYSTEM_PROMPT
    assert "book_pickup" in SYSTEM_PROMPT
    assert "CONFIRMED" in SYSTEM_PROMPT
    assert "50,000" in SYSTEM_PROMPT
    assert "Heavy cargo" in SYSTEM_PROMPT
    assert "mock" in SYSTEM_PROMPT

    prompt = build_chat_prompt()
    messages = prompt.format_messages(messages=[HumanMessage(content="Hello")])
    assert len(messages) == 2


# ---------------------------------------------------------------------------
# Pydantic schema tests
# ---------------------------------------------------------------------------


def test_shipment_details_complete_and_partial_extraction():
    complete = ShipmentDetails(
        sender_name="Asha",
        sender_phone="9876543210",
        pickup_address="12 Industrial Estate",
        pickup_pincode="500001",
        delivery_pincode="110001",
        actual_weight_kg=5.0,
        length_cm=30.0,
        width_cm=20.0,
        height_cm=15.0,
        cod_required=False,
        cod_amount=0.0,
        pickup_slot="10:00-13:00",
    )
    result = build_extraction_result(complete, for_booking=True)
    assert isinstance(result, ShipmentExtractionResult)
    assert result.missing_fields == []
    assert result.requires_operator_approval is False
    assert result.approval_reason is None

    partial = ShipmentDetails(actual_weight_kg=5.0, cod_required=False, cod_amount=0.0)
    missing = compute_missing_fields(partial, for_booking=False)
    assert "pickup_pincode" in missing
    assert "delivery_pincode" in missing
    assert "cod_required" not in missing
    assert "cod_amount" not in missing


def test_shipment_details_distinguishes_missing_cod_from_explicit_false_and_zero():
    unspecified = ShipmentDetails(
        pickup_pincode="500001",
        delivery_pincode="110001",
        actual_weight_kg=2.0,
        length_cm=10.0,
        width_cm=10.0,
        height_cm=10.0,
    )
    assert "cod_required" in compute_missing_fields(unspecified)

    cod_yes_missing_amount = unspecified.model_copy(update={"cod_required": True, "cod_amount": None})
    assert "cod_amount" in compute_missing_fields(cod_yes_missing_amount)

    cod_no_zero = unspecified.model_copy(update={"cod_required": False, "cod_amount": 0.0})
    assert compute_missing_fields(cod_no_zero) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pickup_pincode": "50001"},
        {"delivery_pincode": "11000A"},
        {"actual_weight_kg": 0},
        {"actual_weight_kg": -2.5},
        {"actual_weight_kg": True},
        {"length_cm": -1},
        {"width_cm": 0},
        {"height_cm": float("inf")},
        {"cod_amount": -10},
        {"cod_amount": False},
    ],
)
def test_shipment_details_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        ShipmentDetails(**kwargs)


def test_approval_thresholds_cod_and_heavy_cargo():
    at_cod_limit = ShipmentDetails(cod_amount=COD_APPROVAL_THRESHOLD_INR)
    req, reason = evaluate_approval_requirements(at_cod_limit)
    assert req is False
    assert reason is None

    over_cod_limit = ShipmentDetails(cod_amount=COD_APPROVAL_THRESHOLD_INR + 0.01)
    req, reason = evaluate_approval_requirements(over_cod_limit)
    assert req is True
    assert "50,000" in reason

    normal_weight = ShipmentDetails(actual_weight_kg=60.0)
    req_unconfigured, reason_unconfigured = evaluate_approval_requirements(normal_weight)
    assert req_unconfigured is True
    assert str(HEAVY_CARGO_APPROVAL_THRESHOLD_KG) in reason_unconfigured

    # Explicit flags remain an independent reason for review.
    req_flagged, reason_flagged = evaluate_approval_requirements(
        normal_weight,
        heavy_cargo_flagged=True,
    )
    assert req_flagged is True
    assert "operator review" in reason_flagged

    # The fixed threshold uses strict greater-than.
    req_at_weight, _ = evaluate_approval_requirements(
        ShipmentDetails(actual_weight_kg=50.0),
    )
    req_over_weight, _ = evaluate_approval_requirements(
        ShipmentDetails(actual_weight_kg=50.1),
    )
    assert req_at_weight is False
    assert req_over_weight is True
    req_at_weight_with_legacy_override, _ = evaluate_approval_requirements(
        ShipmentDetails(actual_weight_kg=50.0),
        heavy_cargo_threshold_kg=40.0,
    )
    req_over_weight_with_legacy_override, _ = evaluate_approval_requirements(
        ShipmentDetails(actual_weight_kg=50.1),
        heavy_cargo_threshold_kg=100.0,
    )
    assert req_at_weight_with_legacy_override is False
    assert req_over_weight_with_legacy_override is True

    req_both, reason_both = evaluate_approval_requirements(
        ShipmentDetails(
            actual_weight_kg=50.1,
            cod_amount=COD_APPROVAL_THRESHOLD_INR + 1,
        )
    )
    assert req_both is True
    assert "COD amount" in reason_both
    assert "actual weight" in reason_both.lower()


# ---------------------------------------------------------------------------
# Tool binding & schema validation tests
# ---------------------------------------------------------------------------


def test_tool_binding_and_uniqueness():
    tool_map = get_tool_map(TOOLS)
    for required in (
        "check_pincode_serviceability",
        "calc_shipping_rate",
        "search_rate_card",
        "book_pickup",
        "send_whatsapp_template",
    ):
        assert required in tool_map

    with pytest.raises(ValueError, match="Duplicate tool name"):
        get_tool_map([TOOLS[0], TOOLS[0]])

    class _RecorderLLM:
        def __init__(self):
            self.bound = None

        def bind_tools(self, tools):
            self.bound = tools
            return self

    recorder = _RecorderLLM()
    bound = bind_courier_tools(llm=recorder, tools=TOOLS)
    assert bound is recorder
    assert [t.name for t in recorder.bound] == [t.name for t in TOOLS]


def test_unknown_tool_and_invalid_args_are_rejected():
    tool_map = get_tool_map(TOOLS)
    ctx = ToolExecutionContext()

    unknown = execute_tool_call_safely(
        {"name": "delete_database", "args": {}},
        tool_map,
        ctx,
    )
    assert unknown["error"] == "unknown_tool"

    bad_args = execute_tool_call_safely(
        {"name": "calc_shipping_rate", "args": {"weight_kg": "not-a-number"}},
        tool_map,
        ctx,
    )
    assert bad_args["error"] == "invalid_arguments"

    with pytest.raises(ValueError):
        validate_tool_call_args(tool_map["check_pincode_serviceability"], "900008")


# ---------------------------------------------------------------------------
# Execution guardrail & tool loop tests
# ---------------------------------------------------------------------------


def test_pricing_blocked_before_and_after_failed_serviceability():
    tool_map = get_tool_map(TOOLS)
    ctx = ToolExecutionContext()

    rate_args = {
        "weight_kg": 2.0,
        "length_cm": 20.0,
        "width_cm": 15.0,
        "height_cm": 10.0,
        "zone": "B",
        "is_oda": False,
    }

    before_check = execute_tool_call_safely(
        {"name": "calc_shipping_rate", "args": rate_args},
        tool_map,
        ctx,
    )
    assert before_check["error"] == "serviceability_required"

    # An unknown pincode is a lookup error, not proof of non-serviceability.
    unserv = execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "999999"}},
        tool_map,
        ctx,
    )
    assert unserv["serviceable"] is False
    assert unserv["status"] == "ERROR"

    after_fail = execute_tool_call_safely(
        {"name": "calc_shipping_rate", "args": rate_args},
        tool_map,
        ctx,
    )
    assert after_fail["error"] == "serviceability_lookup_failed"

    # Fresh context with exact matching serviceable synthetic pincode 900008 (Zone B, non-ODA)
    ok_ctx = ToolExecutionContext(pickup_pincode="900008", delivery_pincode="900008")
    serv = execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900008"}},
        tool_map,
        ok_ctx,
    )
    assert serv["serviceable"] is True
    quoted = execute_tool_call_safely(
        {"name": "calc_shipping_rate", "args": rate_args},
        tool_map,
        ok_ctx,
    )
    # Zone B: min 0.5 kg = 50, +3 * 22 = 116, fuel 10% = 11.60, subtotal = 127.60, GST 18% = 22.97, total = 150.57
    assert quoted["zone"] == "B"
    assert quoted["total_inr"] == 150.57


def test_booking_guardrails_block_high_cod_and_heavy_cargo_until_approved(tmp_path, monkeypatch):
    db_file = tmp_path / "guardrail.db"
    init_db(db_file)
    monkeypatch.setattr(booking_module, "DB_PATH", db_file)

    tool_map = get_tool_map(TOOLS)
    booking_args = {
        "sender_name": "Ravi",
        "sender_phone": "9876543210",
        "pickup_address": "Industrial Park",
        "pickup_pincode": "500081",
        "slot_time": "10:00-13:00",
        "chargeable_weight": 5.0,
        "cod_amount": 60000.0,
    }

    blocked_cod = execute_tool_call_safely(
        {"name": "book_pickup", "args": booking_args},
        tool_map,
        ToolExecutionContext(),
    )
    assert blocked_cod["status"] == "APPROVAL_REQUIRED"

    blocked_heavy = execute_tool_call_safely(
        {"name": "book_pickup", "args": {**booking_args, "cod_amount": 0.0, "chargeable_weight": 60.0}},
        tool_map,
        ToolExecutionContext(heavy_cargo_threshold_kg=50.0, actual_weight_kg=60.0),
    )
    assert blocked_heavy["status"] == "APPROVAL_REQUIRED"

    blocked_flagged = execute_tool_call_safely(
        {"name": "book_pickup", "args": {**booking_args, "cod_amount": 0.0}},
        tool_map,
        ToolExecutionContext(heavy_cargo_flagged=True),
    )
    assert blocked_flagged["status"] == "APPROVAL_REQUIRED"

    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0

    approved = execute_tool_call_safely(
        {"name": "book_pickup", "args": booking_args},
        tool_map,
        ToolExecutionContext(operator_approved=True),
    )
    assert approved["status"] == "CONFIRMED"
    assert approved["awb"].startswith("AWB-IND-")


def test_booking_failure_is_not_confirmed_and_max_iterations_enforced():
    tool_map = get_tool_map(TOOLS)
    failed = execute_tool_call_safely(
        {
            "name": "book_pickup",
            "args": {
                "sender_name": "Ravi",
                "sender_phone": "9876543210",
                "pickup_address": "Industrial Park",
                "pickup_pincode": "bad",
                "slot_time": "10:00-13:00",
                "chargeable_weight": 2.0,
                "cod_amount": 0.0,
            },
        },
        tool_map,
        ToolExecutionContext(),
    )
    assert failed["status"] != "CONFIRMED"

    class _LoopingLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_pincode_serviceability",
                        "args": {"pincode": "900008"},
                        "id": "loop_call",
                    }
                ],
            )

    result = run_tool_calling_loop(
        [HumanMessage(content="keep looping")],
        llm=_LoopingLLM(),
        max_iterations=3,
    )
    assert result["status"] == "MAX_ITERATIONS_EXCEEDED"
    assert result["iterations"] == 3
    assert len(result["tool_results"]) == 3


def test_tool_calling_loop_executes_serviceability_then_pricing():
    class _TwoStepLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "check_pincode_serviceability",
                            "args": {"pincode": "900008"},
                            "id": "c1",
                        }
                    ],
                )
            if self.calls == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calc_shipping_rate",
                            "args": {
                                "weight_kg": 2.0,
                                "length_cm": 20.0,
                                "width_cm": 15.0,
                                "height_cm": 10.0,
                                "zone": "B",
                                "is_oda": False,
                                "cod_amount": 0.0,
                            },
                            "id": "c2",
                        }
                    ],
                )
            return AIMessage(content="Final quote ready.")

    result = run_tool_calling_loop(
        [HumanMessage(content="Quote 2 kg parcel to 900008")],
        llm=_TwoStepLLM(),
    )
    assert result["status"] == "COMPLETED"
    assert result["iterations"] == 3
    assert [r["name"] for r in result["tool_results"]] == [
        "check_pincode_serviceability",
        "calc_shipping_rate",
    ]
    assert "Verified quote returned by calc_shipping_rate" in result["final_message"]
    displayed_quote = json.loads(result["final_message"].split("\n", 1)[1])
    assert displayed_quote["total_inr"] == result["tool_results"][-1]["output"]["total_inr"]
    assert result["context"].serviceable is True


def test_tool_calling_loop_does_not_return_unverified_quote_text():
    class _PlainQuoteLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return AIMessage(content="Your verified quote is INR 123.45.")

    result = run_tool_calling_loop(
        [HumanMessage(content="Please quote this shipment.")],
        llm=_PlainQuoteLLM(),
    )

    assert "no calc_shipping_rate result is available" in result["final_message"]
    assert "123.45" not in result["final_message"]


# ---------------------------------------------------------------------------
# Security & correctness regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spoofed_key",
    [
        "operator_approved",
        "approved",
        "is_approved",
        "bypass_approval",
        "skip_approval",
        "force_approve",
    ],
)
def test_llm_cannot_bypass_approval_via_tool_arguments(tmp_path, monkeypatch, spoofed_key):
    db_file = tmp_path / "approval_spoof.db"
    init_db(db_file)
    monkeypatch.setattr(booking_module, "DB_PATH", db_file)

    tool_map = get_tool_map(TOOLS)
    ctx = ToolExecutionContext(operator_approved=False)

    spoofed_args = {
        "sender_name": "Ravi",
        "sender_phone": "9876543210",
        "pickup_address": "Industrial Park",
        "pickup_pincode": "500081",
        "slot_time": "10:00-13:00",
        "chargeable_weight": 5.0,
        "cod_amount": 75000.0,
        spoofed_key: True,
    }

    outcome = execute_tool_call_safely(
        {"name": "book_pickup", "args": spoofed_args},
        tool_map,
        ctx,
    )
    assert outcome["status"] == "BLOCKED"
    assert outcome["error"] == "approval_bypass_rejected"
    assert ctx.operator_approved is False

    # Nested spoofing inside messaging parameters is also rejected
    nested = execute_tool_call_safely(
        {
            "name": "send_whatsapp_template",
            "args": {
                "recipient_phone": "9876543210",
                "template_name": "rate_quote",
                "parameters": {"customer_name": "Ravi", spoofed_key: True},
            },
        },
        tool_map,
        ctx,
    )
    assert nested["status"] == "BLOCKED"
    assert nested["error"] == "approval_bypass_rejected"

    with sqlite3.connect(str(db_file)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0


def test_pricing_rejects_unrelated_incomplete_failed_and_mismatched_serviceability():
    tool_map = get_tool_map(TOOLS)

    # Shipment is 900016 (Zone A, non-ODA) -> 900008 (Zone B, non-ODA)
    ctx = ToolExecutionContext(pickup_pincode="900016", delivery_pincode="900008")

    # Checking an UNRELATED serviceable pincode (900021, Zone B, non-ODA) must NOT authorize pricing
    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900021"}},
        tool_map,
        ctx,
    )
    unrelated = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert unrelated["status"] == "BLOCKED"
    assert unrelated["error"] == "serviceability_required"

    # Checking ONLY pickup must still block until delivery is also checked
    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900016"}},
        tool_map,
        ctx,
    )
    only_pickup = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert only_pickup["status"] == "BLOCKED"
    assert only_pickup["error"] == "serviceability_required"

    # Checking delivery (900008 -> Zone B, is_oda=False) now checks exact pincodes
    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900008"}},
        tool_map,
        ctx,
    )

    # Spoofed cheaper zone A or spoofed is_oda=True must be blocked
    bad_zone = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "A",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert bad_zone["status"] == "BLOCKED"
    assert bad_zone["error"] == "serviceability_mismatch"

    bad_oda = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": True,
            },
        },
        tool_map,
        ctx,
    )
    assert bad_oda["status"] == "BLOCKED"
    assert bad_oda["error"] == "serviceability_mismatch"

    # Exact matching zone B and is_oda=False succeeds
    valid_quote = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert valid_quote["zone"] == "B"
    assert valid_quote["total_inr"] == 150.57


def test_failed_check_cannot_be_masked_by_later_unrelated_success():
    tool_map = get_tool_map(TOOLS)
    ctx = ToolExecutionContext()

    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "999999"}},
        tool_map,
        ctx,
    )
    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900008"}},
        tool_map,
        ctx,
    )

    blocked = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["error"] == "serviceability_lookup_failed"


def test_partial_shipment_context_blocks_pricing():
    tool_map = get_tool_map(TOOLS)
    ctx = ToolExecutionContext(delivery_pincode="900008")
    execute_tool_call_safely(
        {"name": "check_pincode_serviceability", "args": {"pincode": "900008"}},
        tool_map,
        ctx,
    )
    blocked = execute_tool_call_safely(
        {
            "name": "calc_shipping_rate",
            "args": {
                "weight_kg": 2.0,
                "length_cm": 20.0,
                "width_cm": 15.0,
                "height_cm": 10.0,
                "zone": "B",
                "is_oda": False,
            },
        },
        tool_map,
        ctx,
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["error"] == "shipment_pincodes_required"


def test_non_bool_operator_approved_in_context_cannot_bypass_approval(tmp_path, monkeypatch):
    db_file = tmp_path / "strict_bool.db"
    init_db(db_file)
    monkeypatch.setattr(booking_module, "DB_PATH", db_file)

    tool_map = get_tool_map(TOOLS)
    outcome = execute_tool_call_safely(
        {
            "name": "book_pickup",
            "args": {
                "sender_name": "Ravi",
                "sender_phone": "9876543210",
                "pickup_address": "Industrial Park",
                "pickup_pincode": "500081",
                "slot_time": "10:00-13:00",
                "chargeable_weight": 5.0,
                "cod_amount": 75000.0,
            },
        },
        tool_map,
        ToolExecutionContext(operator_approved="yes"),  # type: ignore[arg-type]
    )
    assert outcome["status"] == "APPROVAL_REQUIRED"
