"""Reusable LangGraph nodes for SVC-18 (Day 9).

Connects the LLM, Day 8 system prompt, security guardrails, and registered
Day 6-7 tools without duplicating tool definitions or bypassing approvals.
"""
from collections.abc import Callable, Sequence
import copy
import json
import os
from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.llm_agent import (
    ToolExecutionContext,
    bind_courier_tools,
    execute_tool_call_safely,
    get_tool_map,
)
from app.prompts.schemas import ShipmentDetails, compute_missing_fields
from app.prompts.system import SYSTEM_PROMPT
from app.state import AgentState
from app.tools import NEEDS_APPROVAL, TOOLS

_SECRET_ENV_VARS: tuple[str, ...] = (
    "WHATSAPP_TOKEN",
    "PHONE_NUMBER_ID",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
)


def _scrub_secrets(text: str) -> str:
    scrubbed = text
    for env_name in _SECRET_ENV_VARS:
        secret = os.getenv(env_name, "").strip()
        if secret and secret in scrubbed:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")
    return scrubbed


def _sanitize_tool_outcome(outcome: dict[str, Any]) -> dict[str, Any]:
    """Strip internal error details and secrets before returning data to the LLM/user."""
    sanitized = copy.deepcopy(outcome)
    if sanitized.get("error") == "tool_execution_error":
        sanitized["message"] = "Unable to complete the requested operation right now. Please try again."
    elif isinstance(sanitized.get("message"), str):
        sanitized["message"] = _scrub_secrets(sanitized["message"])
    return sanitized


def _compute_safe_missing_fields(shipment_details: dict[str, Any]) -> list[str]:
    if not shipment_details:
        return compute_missing_fields(ShipmentDetails(), for_booking=False)
    try:
        parsed = ShipmentDetails.model_validate(shipment_details)
    except Exception:
        return []
    return compute_missing_fields(parsed, for_booking=False)


def _build_execution_context(state: AgentState) -> ToolExecutionContext:
    """Build a trusted ToolExecutionContext strictly from external graph state."""
    shipment = state.get("shipment_details") or {}
    checked = copy.deepcopy(state.get("serviceability_results") or {})

    raw_cod = shipment.get("cod_amount")
    cod_amount = (
        float(raw_cod)
        if isinstance(raw_cod, (int, float)) and not isinstance(raw_cod, bool)
        else 0.0
    )
    raw_weight = shipment.get("actual_weight_kg")
    actual_weight_kg = (
        float(raw_weight)
        if isinstance(raw_weight, (int, float)) and not isinstance(raw_weight, bool)
        else None
    )

    pickup_pin = shipment.get("pickup_pincode")
    delivery_pin = shipment.get("delivery_pincode")
    operator_approved = (
        state.get("operator_approval_status") == "approved"
        or state.get("approved") is True
    )

    return ToolExecutionContext(
        serviceability_checked=bool(checked),
        serviceable=bool(checked) and all(
            entry.get("serviceable") is True for entry in checked.values()
        ),
        checked_pincodes=checked,
        pickup_pincode=str(pickup_pin).strip() if isinstance(pickup_pin, str) and pickup_pin.strip() else None,
        delivery_pincode=(
            str(delivery_pin).strip() if isinstance(delivery_pin, str) and delivery_pin.strip() else None
        ),
        operator_approved=operator_approved,
        heavy_cargo_threshold_kg=state.get("heavy_cargo_threshold_kg"),
        heavy_cargo_flagged=state.get("heavy_cargo_flagged") is True,
        cod_amount=cod_amount,
        actual_weight_kg=actual_weight_kg,
    )


def make_agent_node(
    llm: Any = None,
    tools: Sequence[BaseTool] = TOOLS,
    system_prompt: str = SYSTEM_PROMPT,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the agent node that invokes the tool-bound LLM with SYSTEM_PROMPT."""
    bound_model = bind_courier_tools(llm=llm, tools=tools)

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages") or []
        prompt_messages = [SystemMessage(content=system_prompt), *messages]
        try:
            reply = bound_model.invoke(prompt_messages)
        except Exception:
            reply = AIMessage(
                content="I ran into an unexpected error while processing your request. Please try again."
            )
            return {
                "messages": [reply],
                "workflow_status": "error",
            }

        updates: dict[str, Any] = {"messages": [reply]}
        if "shipment_details" in state:
            updates["missing_fields"] = _compute_safe_missing_fields(state.get("shipment_details") or {})

        tool_calls = getattr(reply, "tool_calls", None) or []
        if isinstance(reply, AIMessage) and tool_calls:
            updates["workflow_status"] = "calling_tools"
        else:
            booking = state.get("booking_result")
            if isinstance(booking, dict) and booking.get("status") == "CONFIRMED":
                updates["workflow_status"] = "booked"
            elif state.get("workflow_status") == "error":
                updates["workflow_status"] = "error"
            elif state.get("workflow_status") == "unserviceable":
                updates["workflow_status"] = "unserviceable"
            elif isinstance(state.get("pricing_result"), dict):
                updates["workflow_status"] = "quoted"
            elif updates.get("missing_fields"):
                updates["workflow_status"] = "collecting_details"
            else:
                updates["workflow_status"] = "completed"
        return updates

    return agent_node


def make_approval_node(
    needs_approval: set[str] | frozenset[str] = NEEDS_APPROVAL,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the human-approval gate node for tools listed in NEEDS_APPROVAL."""

    def approval_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        risky = [c for c in calls if c.get("name") in needs_approval]
        is_approved = (
            state.get("approved") is True
            or state.get("operator_approval_status") == "approved"
        )
        if risky and not is_approved:
            return {
                "pending_action": risky[0],
                "operator_approval_status": "pending",
                "workflow_status": "awaiting_approval",
            }
        return {
            "pending_action": None,
            "approved": False,
        }

    return approval_node


def make_tool_node(
    tools: Sequence[BaseTool] = TOOLS,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the safe tool-execution node reusing Day 8 guardrails."""
    tool_map = get_tool_map(tools)

    def tool_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        pending_action = state.get("pending_action")
        if not calls and state.get("approved") is True and isinstance(pending_action, dict):
            calls = [pending_action]
        context = _build_execution_context(state)

        tool_messages: list[ToolMessage] = []
        serviceability_results = copy.deepcopy(state.get("serviceability_results") or {})
        pricing_result = state.get("pricing_result")
        booking_result = state.get("booking_result")
        workflow_status = state.get("workflow_status") or "calling_tools"
        operator_approval_status = state.get("operator_approval_status") or "not_required"

        for idx, call in enumerate(calls):
            call_id = call.get("id") or f"call_{idx}"
            call_name = str(call.get("name", ""))
            raw_outcome = execute_tool_call_safely(call, tool_map, context)
            safe_outcome = _sanitize_tool_outcome(raw_outcome)

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(safe_outcome, ensure_ascii=False),
                    tool_call_id=call_id,
                    name=call_name,
                )
            )

            if call_name == "check_pincode_serviceability":
                args = call.get("args") or {}
                pin = str(args.get("pincode", "")).strip()
                if pin and "error" not in safe_outcome:
                    serviceability_results[pin] = safe_outcome
                    if safe_outcome.get("serviceable") is True:
                        workflow_status = "checking_serviceability"
                    else:
                        workflow_status = "unserviceable"
            elif call_name == "calc_shipping_rate":
                if "error" not in safe_outcome and safe_outcome.get("status") != "BLOCKED":
                    pricing_result = safe_outcome
                    workflow_status = "quoted"
                elif safe_outcome.get("error") == "unserviceable_pincode":
                    workflow_status = "unserviceable"
                else:
                    workflow_status = "error"
            elif call_name == "book_pickup":
                booking_result = safe_outcome
                status = safe_outcome.get("status")
                if status == "CONFIRMED":
                    workflow_status = "booked"
                    operator_approval_status = "not_required"
                    pending_action = None
                elif status == "APPROVAL_REQUIRED":
                    workflow_status = "awaiting_approval"
                    operator_approval_status = "pending"
                    pending_action = call
                else:
                    workflow_status = "error"
                    operator_approval_status = "not_required"
                    pending_action = None
            elif safe_outcome.get("status") == "ERROR":
                workflow_status = "error"

        return {
            "messages": tool_messages,
            "serviceability_results": serviceability_results,
            "pricing_result": pricing_result,
            "booking_result": booking_result,
            "workflow_status": workflow_status,
            "operator_approval_status": operator_approval_status,
            "pending_action": pending_action,
            "approved": False,
        }

    return tool_node


def route_after_agent(
    state: AgentState,
    needs_approval: set[str] | frozenset[str] = NEEDS_APPROVAL,
) -> Literal["approval", "tools", "__end__"]:
    """Route to approval, tools, or END based on the agent's last message."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if state.get("approved") is True and state.get("pending_action") and not calls:
        return "tools"
    if isinstance(last, AIMessage) and calls:
        if any(call.get("name") in needs_approval for call in calls):
            return "approval"
        return "tools"
    return "__end__"


def route_after_approval(state: AgentState) -> Literal["tools", "__end__"]:
    """Stop at END while waiting for human approval; otherwise run tools."""
    return "__end__" if state.get("pending_action") else "tools"
