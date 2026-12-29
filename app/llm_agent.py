"""LLM tool binding and guardrail-enforced execution loop for SVC-18 (Day 8).

Reuses ``app.llm.get_llm`` and ``app.tools.TOOLS`` without modifying existing
Day 1-7 modules. Tool binding and tool execution remain separate steps so
dependencies, schemas, and operator approvals are enforced in code.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
import re
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.llm import get_llm
from app.prompts.schemas import (
    COD_APPROVAL_THRESHOLD_INR,
    HEAVY_CARGO_APPROVAL_THRESHOLD_KG,
)
from app.prompts.system import SYSTEM_PROMPT
from app.tools import TOOLS

load_dotenv()

DEFAULT_MAX_ITERATIONS = 6
_QUOTE_REQUEST_PATTERN = re.compile(
    r"\b(?:quote|rate\s+quote|shipping\s+(?:rate|price|cost)|"
    r"courier\s+(?:rates?|prices?|costs?|charges?)|"
    r"price\s+estimate|rate\s+estimate)\b",
    re.IGNORECASE,
)

# Keys the LLM must never supply to self-approve or bypass operator review.
_FORBIDDEN_APPROVAL_KEYS: frozenset[str] = frozenset({
    "operator_approved",
    "approved",
    "is_approved",
    "bypass_approval",
    "skip_approval",
    "force_approve",
})


@dataclass
class ToolExecutionContext:
    """Trusted external state tracking per-run guardrails across tool calls.

    Approval flags and shipment pincodes must be populated by trusted
    application code, never by LLM-supplied tool arguments.
    """

    serviceability_checked: bool = False
    serviceable: bool = False
    checked_pincodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    pickup_pincode: str | None = None
    delivery_pincode: str | None = None
    operator_approved: bool = False
    # Retained for compatibility; the booking guard uses the fixed 50 kg policy.
    heavy_cargo_threshold_kg: float | None = HEAVY_CARGO_APPROVAL_THRESHOLD_KG
    heavy_cargo_flagged: bool = False
    cod_amount: float = 0.0
    actual_weight_kg: float | None = None


def _find_forbidden_approval_key(value: Any) -> str | None:
    """Recursively scan LLM-supplied arguments for forbidden approval keys."""
    if isinstance(value, dict):
        for key, nested in value.items():
            if isinstance(key, str) and key.strip().lower() in _FORBIDDEN_APPROVAL_KEYS:
                return key
            found = _find_forbidden_approval_key(nested)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = _find_forbidden_approval_key(item)
            if found is not None:
                return found
    return None


def _format_tool_verified_quote(
    messages: Sequence[BaseMessage],
    tool_results: Sequence[dict[str, Any]],
    fallback: str,
) -> str:
    quote_requested = any(
        isinstance(message, HumanMessage)
        and isinstance(message.content, str)
        and _QUOTE_REQUEST_PATTERN.search(message.content)
        for message in messages
    )
    if not quote_requested:
        return fallback

    for result in reversed(tool_results):
        output = result.get("output")
        total = output.get("total_inr") if isinstance(output, dict) else None
        if (
            result.get("name") == "calc_shipping_rate"
            and isinstance(output, dict)
            and output.get("currency") == "INR"
            and isinstance(total, (int, float))
            and not isinstance(total, bool)
            and math.isfinite(float(total))
            and total >= 0
        ):
            return (
                "Verified quote returned by calc_shipping_rate:\n"
                + json.dumps(output, ensure_ascii=False, sort_keys=True)
            )
    return (
        "I can't provide a verified quote because no calc_shipping_rate "
        "result is available. No quote has been calculated."
    )


def get_tool_map(tools: Sequence[BaseTool] = TOOLS) -> dict[str, BaseTool]:
    """Return a name-to-tool mapping and reject duplicate tool names."""
    tool_map: dict[str, BaseTool] = {}
    for tool_obj in tools:
        if tool_obj.name in tool_map:
            raise ValueError(f"Duplicate tool name detected: '{tool_obj.name}'.")
        tool_map[tool_obj.name] = tool_obj
    return tool_map


def bind_courier_tools(llm: Any = None, tools: Sequence[BaseTool] = TOOLS) -> Any:
    """Bind registered courier tools to the configured LangChain chat model."""
    _ = get_tool_map(tools)
    model = llm if llm is not None else get_llm()
    return model.bind_tools(list(tools))


def validate_tool_call_args(tool_obj: BaseTool, raw_args: Any) -> dict[str, Any]:
    """Validate tool arguments against the tool's Pydantic ``args_schema``."""
    if not isinstance(raw_args, dict):
        raise ValueError("Tool arguments must be a dictionary.")
    forbidden = _find_forbidden_approval_key(raw_args)
    if forbidden is not None:
        raise ValueError(
            f"Tool arguments cannot supply approval control key '{forbidden}'."
        )
    schema = getattr(tool_obj, "args_schema", None)
    if schema is None:
        return dict(raw_args)
    if hasattr(schema, "model_validate"):
        validated = schema.model_validate(raw_args)
        return validated.model_dump()
    return dict(raw_args)


def _record_matches_pricing(
    record: dict[str, Any],
    requested_zone: str,
    requested_is_oda: bool,
) -> bool:
    if record.get("serviceable") is not True:
        return False
    rec_zone = record.get("zone")
    rec_is_oda = record.get("is_oda")
    if not isinstance(rec_zone, str) or rec_zone.strip().upper() != requested_zone:
        return False
    if not isinstance(rec_is_oda, bool) or rec_is_oda is not requested_is_oda:
        return False
    return True


def _check_pricing_guardrail(
    validated_args: dict[str, Any],
    context: ToolExecutionContext,
) -> dict[str, Any] | None:
    requested_zone = str(validated_args.get("zone", "")).strip().upper()
    requested_is_oda = bool(validated_args.get("is_oda", False))

    has_pickup = context.pickup_pincode is not None
    has_delivery = context.delivery_pincode is not None

    if has_pickup or has_delivery:
        if not (has_pickup and has_delivery):
            return {
                "status": "BLOCKED",
                "error": "shipment_pincodes_required",
                "message": (
                    "Both pickup_pincode and delivery_pincode must be set in "
                    "execution context before calc_shipping_rate can run."
                ),
            }

        pickup = context.pickup_pincode.strip()
        delivery = context.delivery_pincode.strip()

        for label, pin in (("pickup_pincode", pickup), ("delivery_pincode", delivery)):
            record = context.checked_pincodes.get(pin)
            if record is None:
                return {
                    "status": "BLOCKED",
                    "error": "serviceability_required",
                    "message": (
                        f"check_pincode_serviceability must run for {label} "
                        f"({pin}) before calc_shipping_rate."
                    ),
                }
            if record.get("status") == "ERROR":
                return {
                    "status": "BLOCKED",
                    "error": "serviceability_lookup_failed",
                    "message": (
                        f"Cannot calculate a rate because serviceability for {label} "
                        f"({pin}) could not be verified. Please try again later."
                    ),
                }
            if record.get("serviceable") is not True:
                return {
                    "status": "BLOCKED",
                    "error": "unserviceable_pincode",
                    "message": (
                        f"Cannot calculate shipping rate because {label} "
                        f"({pin}) is not serviceable."
                    ),
                }

        delivery_record = context.checked_pincodes[delivery]
        if not _record_matches_pricing(delivery_record, requested_zone, requested_is_oda):
            return {
                "status": "BLOCKED",
                "error": "serviceability_mismatch",
                "message": (
                    f"Pricing zone/ODA ({requested_zone}, is_oda={requested_is_oda}) "
                    f"does not match verified serviceability for delivery_pincode ({delivery})."
                ),
            }
        return None

    # No explicit shipment pincodes bound in context: require checks to have run,
    # reject if ANY checked pincode failed, and require (zone, is_oda) to match
    # a successfully verified serviceability record.
    if not context.serviceability_checked or not context.checked_pincodes:
        return {
            "status": "BLOCKED",
            "error": "serviceability_required",
            "message": "check_pincode_serviceability must run before calc_shipping_rate.",
        }
    if any(
        entry.get("status") == "ERROR"
        for entry in context.checked_pincodes.values()
    ):
        return {
            "status": "BLOCKED",
            "error": "serviceability_lookup_failed",
            "message": (
                "Cannot calculate a rate because pincode serviceability could not "
                "be verified. Please try again later."
            ),
        }
    if not all(entry.get("serviceable") is True for entry in context.checked_pincodes.values()):
        return {
            "status": "BLOCKED",
            "error": "unserviceable_pincode",
            "message": "Cannot calculate shipping rate because a checked pincode is not serviceable.",
        }
    if not any(
        _record_matches_pricing(entry, requested_zone, requested_is_oda)
        for entry in context.checked_pincodes.values()
    ):
        return {
            "status": "BLOCKED",
            "error": "serviceability_mismatch",
            "message": (
                f"No verified serviceable pincode matches zone='{requested_zone}', "
                f"is_oda={requested_is_oda}."
            ),
        }
    return None


def _check_booking_guardrail(
    validated_args: dict[str, Any],
    context: ToolExecutionContext,
) -> dict[str, Any] | None:
    # Approval MUST come strictly from trusted external context (exact True).
    if context.operator_approved is True:
        return None

    reasons: list[str] = []
    cod_value = max(float(context.cod_amount), float(validated_args.get("cod_amount", 0.0)))
    if cod_value > COD_APPROVAL_THRESHOLD_INR:
        reasons.append(f"COD amount (INR {cod_value:,.2f}) exceeds INR {COD_APPROVAL_THRESHOLD_INR:,.0f}")

    if context.heavy_cargo_flagged:
        reasons.append("heavy cargo is flagged for operator review")

    if context.heavy_cargo_threshold_kg is not None and (
        not math.isfinite(context.heavy_cargo_threshold_kg)
        or context.heavy_cargo_threshold_kg <= 0
    ):
        return {
            "status": "BLOCKED",
            "error": "invalid_configuration",
            "message": "heavy_cargo_threshold_kg must be a finite number greater than 0.",
        }
    threshold = HEAVY_CARGO_APPROVAL_THRESHOLD_KG
    weight = (
        context.actual_weight_kg
        if context.actual_weight_kg is not None
        else validated_args.get("chargeable_weight")
    )
    if weight is not None and float(weight) > threshold:
        reasons.append(
            f"shipment weight ({weight} kg) exceeds {threshold:g} kg"
        )

    if reasons:
        return {
            "status": "APPROVAL_REQUIRED",
            "error": "operator_approval_required",
            "message": (
                "; ".join(reasons)
                + "; operator approval is required before booking."
            ),
        }

    return None


def execute_tool_call_safely(
    tool_call: dict[str, Any],
    tool_map: dict[str, BaseTool],
    context: ToolExecutionContext,
) -> dict[str, Any]:
    """Validate, guardrail-check, and execute a single LLM tool call."""
    tool_name = tool_call.get("name")
    raw_args = tool_call.get("args", {})

    if not isinstance(tool_name, str) or tool_name not in tool_map:
        return {
            "status": "ERROR",
            "error": "unknown_tool",
            "message": f"Tool '{tool_name}' is not registered.",
        }

    forbidden = _find_forbidden_approval_key(raw_args)
    if forbidden is not None:
        return {
            "status": "BLOCKED",
            "error": "approval_bypass_rejected",
            "message": (
                f"LLM tool call cannot supply '{forbidden}'; operator approval "
                "must come from trusted external application state."
            ),
        }

    tool_obj = tool_map[tool_name]
    try:
        validated_args = validate_tool_call_args(tool_obj, raw_args)
    except (ValidationError, ValueError) as exc:
        return {
            "status": "ERROR",
            "error": "invalid_arguments",
            "message": str(exc),
        }

    if tool_name == "calc_shipping_rate":
        blocked = _check_pricing_guardrail(validated_args, context)
        if blocked is not None:
            return blocked

    if tool_name == "book_pickup":
        blocked = _check_booking_guardrail(validated_args, context)
        if blocked is not None:
            return blocked

    try:
        result = tool_obj.invoke(validated_args)
    except Exception as exc:
        return {
            "status": "ERROR",
            "error": "tool_execution_error",
            "message": str(exc),
        }

    if tool_name == "check_pincode_serviceability":
        pin = str(validated_args.get("pincode", "")).strip()
        if isinstance(result, str):
            try:
                parsed_result = json.loads(result)
            except json.JSONDecodeError:
                parsed_result = {"serviceable": False}
        elif isinstance(result, dict):
            parsed_result = result
        else:
            parsed_result = {"serviceable": False}
        context.checked_pincodes[pin] = parsed_result
        context.serviceability_checked = True
        context.serviceable = all(
            entry.get("serviceable") is True for entry in context.checked_pincodes.values()
        )

    if isinstance(result, dict):
        return result
    return {"result": result}


def run_tool_calling_loop(
    messages: list[BaseMessage],
    *,
    llm: Any = None,
    tools: Sequence[BaseTool] = TOOLS,
    context: ToolExecutionContext | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> dict[str, Any]:
    """Run a bounded, guardrail-enforced LLM tool-calling loop.

    Args:
        messages: Initial conversation messages (``SYSTEM_PROMPT`` is prepended
            if the first message is not already a ``SystemMessage``).
        llm: Optional LangChain chat model instance; defaults to ``get_llm()``.
        tools: Registered tools to bind and allow for execution.
        context: Optional ``ToolExecutionContext`` tracking guardrails.
        max_iterations: Maximum number of LLM round trips before stopping.

    Returns:
        Dictionary containing ``status`` (``"COMPLETED"`` or
        ``"MAX_ITERATIONS_EXCEEDED"``), ``final_message``, ``messages``,
        ``tool_results``, ``iterations``, and ``context``.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be greater than 0.")

    tool_map = get_tool_map(tools)
    bound_model = bind_courier_tools(llm=llm, tools=tools)
    exec_context = context if context is not None else ToolExecutionContext()

    convo: list[BaseMessage] = list(messages)
    if not convo or not isinstance(convo[0], SystemMessage):
        convo.insert(0, SystemMessage(content=SYSTEM_PROMPT))

    tool_results: list[dict[str, Any]] = []
    iterations = 0

    while iterations < max_iterations:
        iterations += 1
        response = bound_model.invoke(convo)
        convo.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not isinstance(response, AIMessage) or not tool_calls:
            final_message = (
                response.content
                if hasattr(response, "content")
                else str(response)
            )
            final_message = _format_tool_verified_quote(
                convo,
                tool_results,
                final_message,
            )
            return {
                "status": "COMPLETED",
                "final_message": final_message,
                "messages": convo,
                "tool_results": tool_results,
                "iterations": iterations,
                "context": exec_context,
            }

        for idx, call in enumerate(tool_calls):
            call_id = call.get("id") or f"call_{iterations}_{idx}"
            call_name = str(call.get("name", ""))
            outcome = execute_tool_call_safely(call, tool_map, exec_context)
            tool_results.append({"name": call_name, "args": call.get("args", {}), "output": outcome})
            convo.append(
                ToolMessage(
                    content=json.dumps(outcome, ensure_ascii=False),
                    tool_call_id=call_id,
                    name=call_name,
                )
            )

    return {
        "status": "MAX_ITERATIONS_EXCEEDED",
        "final_message": "Stopped after reaching the maximum number of tool-call iterations.",
        "messages": convo,
        "tool_results": tool_results,
        "iterations": iterations,
        "context": exec_context,
    }
