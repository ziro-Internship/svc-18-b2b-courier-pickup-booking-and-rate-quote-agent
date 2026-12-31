"""Reusable LangGraph nodes for SVC-18 (Day 9).

Connects the LLM, Day 8 system prompt, security guardrails, and registered
Day 6-7 tools without duplicating tool definitions or bypassing approvals.
"""
from collections.abc import Callable, Sequence
import copy
import json
import logging
import math
import os
import re
import uuid
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.types import interrupt
from pydantic import ValidationError

from app.llm_agent import (
    ToolExecutionContext,
    bind_courier_tools,
    execute_tool_call_safely,
    get_tool_map,
)
from app.policies.index import POLICY_DISCLAIMER
from app.prompts.schemas import (
    COD_APPROVAL_THRESHOLD_INR,
    HEAVY_CARGO_APPROVAL_THRESHOLD_KG,
    ShipmentDetails,
    compute_missing_fields,
)
from app.prompts.system import SYSTEM_PROMPT
from app.state import AgentState
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.booking import PickupSlotLookupError, get_available_pickup_slots

logger = logging.getLogger(__name__)

_SECRET_ENV_VARS: tuple[str, ...] = (
    "WHATSAPP_TOKEN",
    "PHONE_NUMBER_ID",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
)

_NUMBER = r"([+-]?\d+(?:\.\d+)?)"
_PICKUP_PIN_PATTERN = re.compile(
    r"\b(?:pickup|pick[- ]?up|origin)\s+(?:postal\s+)?(?:pincode|pin(?:\s*code)?)"
    r"\s*(?:is\s+|[:=#-]\s*)?([^\s,;]+)",
    re.IGNORECASE,
)
_DELIVERY_PIN_PATTERN = re.compile(
    r"\b(?:delivery|drop[- ]?off|destination)\s+(?:postal\s+)?"
    r"(?:pincode|pin(?:\s*code)?)\s*(?:is\s+|[:=#-]\s*)?([^\s,;]+)",
    re.IGNORECASE,
)
_DIMENSIONS_PATTERN = re.compile(
    rf"\b(?:package\s+)?dimensions?\s*(?:are\s+|is\s+|[:=]\s*)?"
    rf"{_NUMBER}\s*[x×]\s*{_NUMBER}\s*[x×]\s*{_NUMBER}\s*"
    r"(?:cm|cms|centimeters?)\b",
    re.IGNORECASE,
)
_TEXT_FIELD_LABEL_PATTERN = re.compile(
    r"\b(?:sender\s+name|sender\s+phone(?:\s+number)?|pickup\s+address|"
    r"requested\s+pickup\s+slot|pickup\s+slot)"
    r"(?:\s*[:=]\s*|\s+(?:is|are)\s+|\s+)",
    re.IGNORECASE,
)
_BOOKING_REFUSAL_PATTERNS = (
    re.compile(
        r"\b(?:do not|don't|dont|never)\s+(?:want\s+to\s+)?"
        r"(?:book|reserve|schedule|arrange)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+(?:need\s+to\s+)?(?:booking|book|reservation|reserve|schedule|arrange)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rate\s+)?quote\s+only\b|"
        r"\bonly\s+(?:want|need)\s+(?:(?:a|the)\s+)?(?:rate\s+)?quote\b",
        re.IGNORECASE,
    ),
)
_BOOKING_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:please\s+)?(?:book|reserve|schedule|arrange)\s+"
        r"(?:(?:this|the|a|my|our)\s+)?(?:pickup|courier|shipment|parcel|it)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i|we)\s+(?:want|need|would like)\s+to\s+"
        r"(?:book|reserve|schedule|arrange)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:can|could)\s+you\s+(?:please\s+)?"
        r"(?:book|reserve|schedule|arrange)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i|we)\s+(?:want|need|would like)\s+"
        r"(?:a|the)\s+(?:booking|reservation)\b",
        re.IGNORECASE,
    ),
)
_QUOTE_REQUEST_PATTERN = re.compile(
    r"\b(?:quote|rate\s+quote|shipping\s+(?:rate|price|cost)|"
    r"courier\s+(?:rates?|prices?|costs?|charges?)|"
    r"price\s+estimate|rate\s+estimate)\b",
    re.IGNORECASE,
)
_POLICY_QUESTION_PATTERNS = (
    re.compile(
        r"\bclaims?\s+(?:policy|process|procedure|rules?)\b|"
        r"\b(?:policy|process|procedure)\s+(?:for|about|on)\s+"
        r"(?:a\s+)?(?:lost|missing|damaged)\b|"
        r"\b(?:lost|missing|damaged)\s+(?:shipment|parcel)\s+claims?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what|which)\s+(?:items?|goods?)\s+(?:are\s+)?"
        r"(?:prohibited|restricted)\b|"
        r"\b(?:prohibited|restricted)\s+(?:items?|goods?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bhow\s+(?:should|do|can)\s+(?:i|we|you)\s+"
        r"(?:package|pack|wrap)\b|"
        r"\bhow\s+to\s+(?:package|pack|wrap)\b|"
        r"\b(?:packaging|package)\s+"
        r"(?:rules?|requirements?|guidance|policy)\b|"
        r"\b(?:rules?|requirements?)\s+for\s+packaging\b",
        re.IGNORECASE,
    ),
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


def _compute_safe_missing_fields(
    shipment_details: dict[str, Any],
    *,
    for_booking: bool = False,
) -> list[str]:
    parsed = ShipmentDetails.model_validate(shipment_details)
    return compute_missing_fields(parsed, for_booking=for_booking)


def _human_texts(messages: Sequence[Any]) -> list[str]:
    return [
        message.content
        for message in messages
        if isinstance(message, HumanMessage) and isinstance(message.content, str)
    ]


def _latest_policy_tool_message(messages: Sequence[Any]) -> ToolMessage | None:
    latest_human_index = max(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, HumanMessage)
        ),
        default=-1,
    )
    if latest_human_index < 0:
        return None
    return next(
        (
            message
            for message in reversed(messages[latest_human_index + 1:])
            if isinstance(message, ToolMessage) and message.name == "search_policy"
        ),
        None,
    )


def _failed_whatsapp_tool_status(messages: Sequence[Any]) -> str | None:
    latest_ai_index = max(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, AIMessage)
        ),
        default=-1,
    )
    for message in messages[latest_ai_index + 1:]:
        if (
            not isinstance(message, ToolMessage)
            or message.name != "send_whatsapp_template"
        ):
            continue
        try:
            outcome = json.loads(message.content)
        except (TypeError, json.JSONDecodeError):
            return "UNKNOWN"
        if not isinstance(outcome, dict) or outcome.get("status") != "SUCCESS":
            status = outcome.get("status") if isinstance(outcome, dict) else None
            return status if isinstance(status, str) else "UNKNOWN"
    return None


def _extract_labeled_text(text: str, pattern: str) -> str | None:
    match = re.search(
        rf"\b(?:{pattern})(?:\s*[:=]\s*|\s+(?:is|are)\s+|\s+)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None

    next_label = _TEXT_FIELD_LABEL_PATTERN.search(text, match.end())
    value_end = next_label.start() if next_label else len(text)
    value = text[match.end():value_end].strip()

    value = re.split(
        r",?\s*(?=(?:pickup|delivery)\s+(?:pincode|pin)|"
        r"weight\s*[:=]|dimensions?\s*[:=]|COD\s*(?:amount)?\s*[:=])",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    return value.rstrip(",;.").strip() or None


def _extract_details_from_text(text: str) -> dict[str, Any]:
    """Extract only explicitly labeled shipment facts from a user message."""
    extracted: dict[str, Any] = {}

    for field, pattern in (
        ("pickup_pincode", _PICKUP_PIN_PATTERN),
        ("delivery_pincode", _DELIVERY_PIN_PATTERN),
    ):
        match = pattern.search(text)
        if match:
            extracted[field] = match.group(1).strip().rstrip(".,")

    if "pickup_pincode" not in extracted or "delivery_pincode" not in extracted:
        route = re.search(r"\bfrom\s+(\d{6})\s+to\s+(\d{6})\b", text, re.IGNORECASE)
        if route:
            extracted.setdefault("pickup_pincode", route.group(1))
            extracted.setdefault("delivery_pincode", route.group(2))

    weight = re.search(
        rf"\b(?:actual\s+)?weight\s*(?:is\s+|[:=]\s*)?{_NUMBER}\s*"
        r"(?:kg|kgs|kilograms?)\b",
        text,
        re.IGNORECASE,
    )
    if not weight:
        weight = re.search(
            rf"\b{_NUMBER}\s*(?:kg|kgs|kilograms?)\s+(?:parcel|package)\b",
            text,
            re.IGNORECASE,
        )

    if weight:
        extracted["actual_weight_kg"] = float(weight.group(1))
    dimensions = _DIMENSIONS_PATTERN.search(text)
    if dimensions:
        extracted.update(
            length_cm=float(dimensions.group(1)),
            width_cm=float(dimensions.group(2)),
            height_cm=float(dimensions.group(3)),
        )
    else:
        for field in ("length_cm", "width_cm", "height_cm"):
            label = field.removesuffix("_cm")
            match = re.search(
                rf"\b{label}\s*(?:is\s+|[:=]\s*)?{_NUMBER}\s*"
                r"(?:cm|cms|centimeters?)\b",
                text,
                re.IGNORECASE,
            )
            if match:
                extracted[field] = float(match.group(1))

    no_cod = re.search(
        r"\b(?:no|without)\s+(?:cash[- ]on[- ]delivery|COD)\b|"
        r"\b(?:cash[- ]on[- ]delivery|COD)\s+(?:is\s+)?"
        r"(?:not\s+required|not\s+needed|no|none)\b|"
        r"\b(?:COD|cash[- ]on[- ]delivery)\s+required\s*[:=]\s*(?:no|false)\b|"
        r"\bCOD\s*[:=]\s*(?:no|false|none)\b",
        text,
        re.IGNORECASE,
    )
    if no_cod:
        extracted.update(cod_required=False, cod_amount=0.0)
    else:
        cod_amount = re.search(
            r"\b(?:COD\s+amount|cash[- ]on[- ]delivery\s+amount)\s*"
            r"(?:is\s+|[:=]\s*)?(?:INR\s*|Rs\.?\s*|₹\s*)?"
            r"([+-]?[\d,]+(?:\.\d+)?)\b|"
            r"\bCOD\b[^\d\n]{0,30}([+-]?[\d,]+(?:\.\d+)?)\b",
            text,
            re.IGNORECASE,
        )
        if cod_amount:
            raw_amount = next(value for value in cod_amount.groups() if value is not None)
            amount = float(raw_amount.replace(",", ""))
            extracted["cod_amount"] = amount
            if amount >= 0:
                explicitly_required = re.search(
                    r"\b(?:COD|cash[- ]on[- ]delivery)\b.{0,24}\b(?:required|yes)\b",
                    text,
                    re.IGNORECASE,
                )
                extracted["cod_required"] = amount > 0 or bool(explicitly_required)
        elif re.search(
            r"\b(?:COD|cash[- ]on[- ]delivery)\b.{0,24}\b(?:required|yes)\b",
            text,
            re.IGNORECASE,
        ):
            extracted["cod_required"] = True

    text_fields = (
        ("sender_name", r"sender\s+name"),
        ("sender_phone", r"sender\s+phone(?:\s+number)?"),
        ("pickup_address", r"pickup\s+address"),
        ("pickup_slot", r"(?:requested\s+)?pickup\s+slot"),
    )
    for field, pattern in text_fields:
        value = _extract_labeled_text(text, pattern)
        if value:
            extracted[field] = value

    return extracted


def _booking_intent_from_text(text: str) -> bool | None:
    """Return the latest explicit booking intent in a user message, if any."""
    events: list[tuple[int, int, bool]] = [
        (match.start(), match.end(), False)
        for pattern in _BOOKING_REFUSAL_PATTERNS
        for match in pattern.finditer(text)
    ]
    refusals = [(start, end) for start, end, _ in events]
    for pattern in _BOOKING_REQUEST_PATTERNS:
        for match in pattern.finditer(text):
            if any(match.start() < end and start < match.end() for start, end in refusals):
                continue
            events.append((match.start(), match.end(), True))
    if not events:
        return None
    return max(events, key=lambda event: event[0])[2]


def _is_policy_question(text: str) -> bool:
    return any(pattern.search(text) for pattern in _POLICY_QUESTION_PATTERNS)


def _collect_shipment_details(state: AgentState) -> tuple[dict[str, Any], list[str], bool, bool]:
    details = dict(state.get("shipment_details") or {})
    texts = _human_texts(state.get("messages") or [])
    booking_result = state.get("booking_result")
    confirmed_booking = (
        isinstance(booking_result, dict) and booking_result.get("status") == "CONFIRMED"
    )
    confirmed_slot = booking_result.get("slot") if confirmed_booking else None
    if isinstance(confirmed_slot, str) and confirmed_slot:
        details["pickup_slot"] = confirmed_slot
    available_slots: set[str] | None = None

    booking_requested = state.get("booking_requested") is True
    for text in texts:
        intent = _booking_intent_from_text(text)
        if intent is not None:
            booking_requested = intent
    latest_text = texts[-1] if texts else ""
    latest_booking_intent = _booking_intent_from_text(latest_text)
    if (
        _is_policy_question(latest_text)
        and _QUOTE_REQUEST_PATTERN.search(latest_text) is None
        and latest_booking_intent is not True
    ):
        return details, [], booking_requested, False

    shipment_requested = bool(details) or booking_requested or any(
        _QUOTE_REQUEST_PATTERN.search(text) for text in texts
    )
    if not shipment_requested:
        return details, [], booking_requested, False

    for text in texts:
        for field, value in _extract_details_from_text(text).items():
            if field == "pickup_slot":
                if confirmed_booking:
                    continue
                if available_slots is None:
                    available_slots = set(get_available_pickup_slots())
                if value not in available_slots:
                    details.pop(field, None)
                    continue
            if field == "sender_phone" and not _is_valid_indian_phone(value):
                details.pop(field, None)
                continue
            try:
                validated = ShipmentDetails.model_validate({field: value})
            except ValidationError:
                details.pop(field, None)
                if field == "cod_amount":
                    details.pop("cod_required", None)
            else:
                details[field] = getattr(validated, field)

    if "pickup_slot" in details and not confirmed_booking:
        if available_slots is None:
            available_slots = set(get_available_pickup_slots())
        if details["pickup_slot"] not in available_slots:
            details.pop("pickup_slot")

    if "sender_phone" in details and not _is_valid_indian_phone(details["sender_phone"]):
        details.pop("sender_phone")

    parsed = ShipmentDetails.model_validate(details)
    collected = parsed.model_dump(exclude_none=True)
    if parsed.cod_required is False and parsed.cod_amount is None:
        collected["cod_amount"] = 0.0
    missing = _compute_safe_missing_fields(collected, for_booking=booking_requested)
    return collected, missing, booking_requested, True


def _missing_details_question(
    missing_fields: Sequence[str],
    available_pickup_slots: Sequence[str] = (),
) -> str:
    missing = set(missing_fields)
    questions: list[str] = []
    labels = (
        ("pickup_pincode", "pickup pincode (6 digits)"),
        ("delivery_pincode", "delivery pincode (6 digits)"),
        ("actual_weight_kg", "actual parcel weight in kg"),
    )
    questions.extend(label for field, label in labels if field in missing)

    dimension_fields = {"length_cm", "width_cm", "height_cm"}
    if missing & dimension_fields:
        questions.append("package dimensions (length × width × height in cm)")

    if "cod_required" in missing:
        questions.append("whether COD is required and, if so, the COD amount in INR")
    elif "cod_amount" in missing:
        questions.append("the COD amount in INR")

    booking_labels = (
        ("sender_name", "sender name"),
        ("sender_phone", "sender phone number"),
        ("pickup_address", "pickup address"),
    )
    questions.extend(label for field, label in booking_labels if field in missing)
    if "pickup_slot" in missing:
        if available_pickup_slots:
            options = ", ".join(available_pickup_slots)
            questions.append(
                f"requested pickup slot (choose an available slot: {options})"
            )
        else:
            questions.append(
                "requested pickup slot (no slots are currently available; please try again later)"
            )
    if not questions:
        return "Please provide the missing shipment details."
    return "Please provide " + ", ".join(questions) + "."


def _pickup_slot_lookup_error() -> dict[str, Any]:
    return {
        "messages": [
            AIMessage(
                content=(
                    "I couldn't check pickup slot availability right now. "
                    "Please try again later."
                )
            )
        ],
        "workflow_status": "error",
    }


def _numeric_matches(actual: Any, expected: Any) -> bool:
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or isinstance(expected, bool)
        or not isinstance(expected, (int, float))
    ):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)


def _verified_quote_matches(
    shipment_details: dict[str, Any],
    pricing_result: dict[str, Any] | None,
    pricing_request: dict[str, Any] | None,
    serviceability_results: dict[str, dict[str, Any]],
) -> bool:
    if not isinstance(pricing_result, dict) or not isinstance(pricing_request, dict):
        return False
    try:
        shipment = ShipmentDetails.model_validate(shipment_details)
    except ValidationError:
        return False

    for shipment_field, request_field in (
        ("actual_weight_kg", "weight_kg"),
        ("length_cm", "length_cm"),
        ("width_cm", "width_cm"),
        ("height_cm", "height_cm"),
        ("cod_amount", "cod_amount"),
    ):
        expected = getattr(shipment, shipment_field)
        if expected is None or not _numeric_matches(
            pricing_request.get(request_field), expected
        ):
            return False

    delivery_record = serviceability_results.get(shipment.delivery_pincode or "")
    if not isinstance(delivery_record, dict) or delivery_record.get("serviceable") is not True:
        return False
    zone = delivery_record.get("zone")
    is_oda = delivery_record.get("is_oda")
    if (
        not isinstance(zone, str)
        or str(pricing_request.get("zone", "")).strip().upper() != zone.strip().upper()
        or pricing_request.get("is_oda") is not is_oda
    ):
        return False

    total = pricing_result.get("total_inr")
    return (
        pricing_result.get("currency") == "INR"
        and isinstance(total, (int, float))
        and not isinstance(total, bool)
        and math.isfinite(float(total))
        and total >= 0
    )


def _format_verified_quote(
    pricing_result: dict[str, Any],
    booking_result: dict[str, Any] | None = None,
) -> str:
    parts = []
    if isinstance(booking_result, dict) and booking_result.get("status") == "CONFIRMED":
        parts.append(
            "Pickup confirmed by book_pickup"
            + (
                f" (AWB: {booking_result['awb']})"
                if isinstance(booking_result.get("awb"), str)
                else ""
            )
            + "."
        )
    parts.append(
        "Verified quote returned by calc_shipping_rate:\n"
        + json.dumps(pricing_result, ensure_ascii=False, sort_keys=True)
    )
    return "\n\n".join(parts)


def _phone_digits(phone: Any) -> str:
    if not isinstance(phone, str):
        return ""
    digits = re.sub(r"\D", "", phone)
    return digits[2:] if len(digits) == 12 and digits.startswith("91") else digits


def _is_valid_indian_phone(phone: Any) -> bool:
    if not isinstance(phone, str):
        return False
    cleaned = re.sub(r"[\s\-()]", "", phone.strip())
    return re.fullmatch(r"(?:\+91|91)?[6-9]\d{9}", cleaned) is not None


def _blocked_tool_call(error: str, message: str) -> dict[str, Any]:
    return {"status": "BLOCKED", "error": error, "message": message}


def _check_graph_tool_prerequisites(
    call_name: str,
    args: dict[str, Any],
    *,
    shipment_details: dict[str, Any],
    booking_requested: bool,
    serviceability_results: dict[str, dict[str, Any]],
    pricing_result: dict[str, Any] | None,
    pricing_request: dict[str, Any] | None,
    booking_result: dict[str, Any] | None,
) -> dict[str, Any] | None:
    shipment = ShipmentDetails.model_validate(shipment_details)
    if call_name == "check_pincode_serviceability":
        pin = str(args.get("pincode", "")).strip()
        if pin not in {shipment.pickup_pincode, shipment.delivery_pincode}:
            return _blocked_tool_call(
                "pincode_not_in_shipment",
                "Only a pickup or delivery pincode explicitly provided by the user can be checked.",
            )

    if call_name == "calc_shipping_rate":
        required = compute_missing_fields(shipment)
        if required:
            return _blocked_tool_call(
                "missing_shipment_details",
                "Collect all required shipment details before calculating a rate.",
            )
        for field, argument in (
            ("actual_weight_kg", "weight_kg"),
            ("length_cm", "length_cm"),
            ("width_cm", "width_cm"),
            ("height_cm", "height_cm"),
            ("cod_amount", "cod_amount"),
        ):
            expected = getattr(shipment, field)
            actual = args.get(argument, 0.0 if argument == "cod_amount" else None)
            if not _numeric_matches(actual, expected):
                return _blocked_tool_call(
                    "shipment_details_mismatch",
                    f"{argument} must match the value provided by the user.",
                )
        for pin in (shipment.pickup_pincode, shipment.delivery_pincode):
            result = serviceability_results.get(pin or "")
            if result is None:
                return _blocked_tool_call(
                    "serviceability_required",
                    f"Check serviceability for pincode {pin} before calculating a rate.",
                )
            if result.get("status") == "ERROR":
                return _blocked_tool_call(
                    "serviceability_lookup_failed",
                    "Pincode serviceability could not be verified; a rate cannot be calculated. Please try again later.",
                )
            if result.get("serviceable") is not True:
                return _blocked_tool_call(
                    "unserviceable_pincode",
                    f"Pincode {pin} is not serviceable; a rate cannot be calculated.",
                )

    if call_name == "book_pickup":
        if not booking_requested:
            return _blocked_tool_call(
                "booking_not_requested",
                "A pickup booking requires an explicit request from the user.",
            )
        required = compute_missing_fields(shipment, for_booking=True)
        if required:
            return _blocked_tool_call(
                "missing_booking_details",
                "Collect all required pickup booking details before booking.",
            )
        if not _verified_quote_matches(
            shipment_details,
            pricing_result,
            pricing_request,
            serviceability_results,
        ):
            return _blocked_tool_call(
                "pricing_required",
                "Calculate a matching shipment rate with calc_shipping_rate before booking.",
            )
        for pin in (shipment.pickup_pincode, shipment.delivery_pincode):
            result = serviceability_results.get(pin or "")
            if result is None:
                return _blocked_tool_call(
                    "serviceability_required",
                    f"Check serviceability for pincode {pin} before booking.",
                )
            if result.get("status") == "ERROR":
                return _blocked_tool_call(
                    "serviceability_lookup_failed",
                    "Pincode serviceability could not be verified; a pickup cannot be booked. Please try again later.",
                )
            if result.get("serviceable") is not True:
                return _blocked_tool_call(
                    "unserviceable_pincode",
                    f"Pincode {pin} is not serviceable; a pickup cannot be booked.",
                )
        comparisons = (
            ("sender_name", shipment.sender_name),
            ("sender_phone", shipment.sender_phone),
            ("pickup_address", shipment.pickup_address),
            ("pickup_pincode", shipment.pickup_pincode),
            ("cod_amount", shipment.cod_amount),
        )
        for argument, expected in comparisons:
            actual = args.get(argument)
            if argument == "sender_phone":
                matches = _phone_digits(actual) == _phone_digits(expected)
            elif argument == "cod_amount":
                matches = _numeric_matches(actual, expected)
            else:
                matches = isinstance(actual, str) and actual.strip() == expected
            if not matches:
                return _blocked_tool_call(
                    "booking_details_mismatch",
                    f"{argument} must match the value provided by the user.",
                )
        if not _numeric_matches(
            args.get("chargeable_weight"),
            pricing_result.get("chargeable_weight_kg"),
        ):
            return _blocked_tool_call(
                "booking_weight_mismatch",
                "chargeable_weight must match the verified pricing result.",
            )
        if args.get("slot_time") != shipment.pickup_slot:
            return _blocked_tool_call(
                "booking_details_mismatch",
                "slot_time must match the pickup slot provided by the user.",
            )

    if call_name == "send_whatsapp_template":
        template = args.get("template_name")
        parameters = args.get("parameters")
        if not isinstance(parameters, dict):
            return _blocked_tool_call("invalid_template_parameters", "Template parameters are required.")
        if template == "booking_confirmation":
            if not isinstance(booking_result, dict) or booking_result.get("status") != "CONFIRMED":
                return _blocked_tool_call(
                    "booking_confirmation_required",
                    "A booking confirmation template can be sent only after a confirmed booking.",
                )
            expected_values = {
                "customer_name": shipment.sender_name,
                "booking_id": booking_result.get("booking_id"),
                "awb": booking_result.get("awb"),
                "slot": booking_result.get("slot"),
            }
        elif template == "rate_quote":
            if not _verified_quote_matches(
                shipment_details,
                pricing_result,
                pricing_request,
                serviceability_results,
            ):
                return _blocked_tool_call(
                    "pricing_required",
                    "A rate quote template requires a matching calc_shipping_rate result.",
                )
            expected_values = {
                "customer_name": shipment.sender_name,
                "total_rate": pricing_result.get("total_inr"),
                "chargeable_weight": pricing_result.get("chargeable_weight_kg"),
            }
        elif template == "tracking_update":
            return _blocked_tool_call(
                "tracking_state_unavailable",
                "A tracking notification requires a verified tracking status, which is not available in this workflow.",
            )
        else:
            return _blocked_tool_call(
                "unsupported_notification",
                "Only verified booking confirmations and rate quotes can be sent by this graph.",
            )

        if not shipment.sender_name or not shipment.sender_phone:
            return _blocked_tool_call(
                "sender_contact_required",
                "The sender's name and phone number must be provided before sending a notification.",
            )
        if _phone_digits(args.get("recipient_phone")) != _phone_digits(shipment.sender_phone):
            return _blocked_tool_call(
                "recipient_mismatch",
                "The notification recipient must be the sender's phone number provided by the user.",
            )
        for field, expected in expected_values.items():
            actual = parameters.get(field)
            matches = (
                _numeric_matches(actual, expected)
                if isinstance(expected, (int, float)) and not isinstance(expected, bool)
                else str(actual or "").strip() == str(expected)
            )
            if not matches:
                return _blocked_tool_call(
                    "template_details_mismatch",
                    f"Template parameter '{field}' must match verified shipment data.",
                )

    return None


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
        heavy_cargo_threshold_kg=HEAVY_CARGO_APPROVAL_THRESHOLD_KG,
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
        failed_notification_status = _failed_whatsapp_tool_status(messages)
        if failed_notification_status is not None:
            booking_result = state.get("booking_result")
            booking_confirmed = (
                isinstance(booking_result, dict)
                and booking_result.get("status") == "CONFIRMED"
            )
            prefix = "The pickup remains confirmed. " if booking_confirmed else ""
            if failed_notification_status in {"BLOCKED", "INVALID_INPUT"}:
                content = (
                    prefix
                    + "The WhatsApp notification did not pass validation; no notification was sent."
                )
            else:
                content = prefix + "The WhatsApp notification could not be confirmed."
            return {"messages": [AIMessage(content=content)]}

        policy_message = _latest_policy_tool_message(messages)
        policy_citations: list[str] = []
        if policy_message is not None:
            try:
                policy_result = json.loads(policy_message.content)
            except (TypeError, json.JSONDecodeError):
                policy_result = {}
            raw_results = (
                policy_result.get("results")
                if isinstance(policy_result, dict)
                else None
            )
            policy_citations = [
                result["citation"]
                for result in raw_results or []
                if isinstance(result, dict)
                and isinstance(result.get("citation"), str)
                and result["citation"].strip()
            ]
            if (
                not isinstance(policy_result, dict)
                or policy_result.get("status") != "FOUND"
                or not policy_citations
            ):
                fallback = (
                    policy_result.get("message")
                    if isinstance(policy_result, dict)
                    else None
                )
                if not isinstance(fallback, str) or not fallback.strip():
                    fallback = (
                        "No relevant sample-policy evidence could be verified. "
                        "Please confirm with the official courier company."
                    )
                return {
                    "messages": [AIMessage(content=fallback)],
                    "workflow_status": "completed",
                }

        try:
            shipment_details, missing_fields, booking_requested, shipment_active = (
                _collect_shipment_details(state)
            )
        except PickupSlotLookupError:
            return _pickup_slot_lookup_error()
        updates: dict[str, Any] = {}
        if shipment_active:
            updates.update(
                shipment_details=shipment_details,
                missing_fields=missing_fields,
                booking_requested=booking_requested,
            )
            if missing_fields:
                try:
                    available_pickup_slots = (
                        get_available_pickup_slots()
                        if "pickup_slot" in missing_fields
                        else ()
                    )
                except PickupSlotLookupError:
                    return _pickup_slot_lookup_error()
                updates.update(
                    messages=[
                        AIMessage(
                            content=_missing_details_question(
                                missing_fields,
                                available_pickup_slots,
                            )
                        )
                    ],
                    workflow_status="collecting_details",
                )
                return updates
        if state.get("pending_action") and state.get("approved") is not True:
            updates.update(
                messages=[
                    AIMessage(
                        content="This action is waiting for trusted operator approval."
                    )
                ],
                workflow_status="awaiting_approval",
            )
            return updates

        serviceability_results = state.get("serviceability_results") or {}
        for pin in (
            shipment_details.get("pickup_pincode"),
            shipment_details.get("delivery_pincode"),
        ):
            result = serviceability_results.get(pin) if isinstance(pin, str) else None
            if isinstance(result, dict) and result.get("status") == "ERROR":
                updates.update(
                    messages=[
                        AIMessage(
                            content=(
                                "I couldn't verify pincode serviceability because "
                                "the lookup data is invalid or unavailable. I can't "
                                "calculate a rate or proceed with a pickup booking "
                                "until serviceability can be confirmed. Please try again later. "
                                "No quote has been calculated."
                            )
                        )
                    ],
                    workflow_status="error",
                )
                return updates

        prompt = system_prompt
        if shipment_active:
            prompt += (
                "\n\nTrusted shipment details extracted from explicit user messages:\n"
                f"{json.dumps(shipment_details, ensure_ascii=False, sort_keys=True)}\n"
                f"Booking requested: {booking_requested}.\n"
                "Use these values exactly. Do not invent or substitute any shipment value."
            )
        prompt_messages = [SystemMessage(content=prompt), *messages]
        try:
            reply = bound_model.invoke(prompt_messages)
        except Exception:
            logger.exception(
                "Bound chat model invocation failed; returning the generic agent error."
            )
            reply = AIMessage(
                content="I ran into an unexpected error while processing your request. Please try again."
            )
            updates.update(messages=[reply], workflow_status="error")
            return updates

        tool_calls = getattr(reply, "tool_calls", None) or []
        if isinstance(reply, AIMessage) and not tool_calls and policy_citations:
            if isinstance(reply.content, str):
                content = reply.content.rstrip()
                missing_citations = [
                    citation for citation in policy_citations if citation not in content
                ]
                if missing_citations:
                    content += (
                        "\n\nSources (sample data; not official):\n"
                        + "\n".join(f"- {citation}" for citation in missing_citations)
                    )
                if POLICY_DISCLAIMER not in content:
                    content += f"\n\n{POLICY_DISCLAIMER}"
                reply = reply.model_copy(update={"content": content})

        quote_requested = any(
            _QUOTE_REQUEST_PATTERN.search(text) for text in _human_texts(messages)
        )
        if shipment_active and quote_requested and isinstance(reply, AIMessage) and not tool_calls:
            pricing_result = state.get("pricing_result")
            if _verified_quote_matches(
                shipment_details,
                pricing_result,
                state.get("pricing_request"),
                state.get("serviceability_results") or {},
            ):
                reply = AIMessage(
                    content=_format_verified_quote(
                        pricing_result,
                        state.get("booking_result"),
                    )
                )
            else:
                reply = AIMessage(
                    content=(
                        "I can't provide a verified quote because no matching "
                        "calc_shipping_rate result is available. No quote has been calculated."
                    )
                )


        cod_val = shipment_details.get("cod_amount") or 0.0
        weight_val = shipment_details.get("actual_weight_kg") or 0.0
        is_high_value_booking = booking_requested and (cod_val > COD_APPROVAL_THRESHOLD_INR or weight_val > HEAVY_CARGO_APPROVAL_THRESHOLD_KG)
        booking_result = state.get("booking_result")
        booking_confirmed = isinstance(booking_result, dict) and booking_result.get("status") == "CONFIRMED"

        if is_high_value_booking and not booking_confirmed and isinstance(reply, AIMessage) and not tool_calls:
            reasons: list[str] = []
            if cod_val > COD_APPROVAL_THRESHOLD_INR:
                reasons.append(f"COD amount INR {cod_val:,.2f} exceeds INR {COD_APPROVAL_THRESHOLD_INR:,.0f}")
            if weight_val > HEAVY_CARGO_APPROVAL_THRESHOLD_KG:
                reasons.append(f"weight exceeds {HEAVY_CARGO_APPROVAL_THRESHOLD_KG:g} kg")
            reason_str = " and ".join(reasons) if len(reasons) == 2 else (reasons[0] if reasons else "")
            reply = AIMessage(
                content=(
                    "Operator approval is required before booking this shipment "
                    f"({reason_str}). No booking has been created."
                )
            )

        updates["messages"] = [reply]

        if isinstance(reply, AIMessage) and tool_calls:
            updates["workflow_status"] = "calling_tools"
        else:
            booking = state.get("booking_result")
            if isinstance(booking, dict) and booking.get("status") == "CONFIRMED":
                updates["workflow_status"] = "booked"
            elif state.get("pending_action"):
                updates["workflow_status"] = "awaiting_approval"
            elif state.get("workflow_status") == "error":
                updates["workflow_status"] = "error"
            elif state.get("workflow_status") == "unserviceable":
                updates["workflow_status"] = "unserviceable"
            elif _verified_quote_matches(
                shipment_details,
                state.get("pricing_result"),
                state.get("pricing_request"),
                state.get("serviceability_results") or {},
            ):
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
        booking_call = next(
            (call for call in calls if call.get("name") == "book_pickup"),
            None,
        )
        if booking_call is not None:
            shipment = ShipmentDetails.model_validate(
                state.get("shipment_details") or {}
            )
            reasons: list[str] = []
            if (
                shipment.cod_amount is not None
                and shipment.cod_amount > COD_APPROVAL_THRESHOLD_INR
            ):
                reasons.append(
                    f"COD amount exceeds INR {COD_APPROVAL_THRESHOLD_INR:,.0f}"
                )
            if (
                shipment.actual_weight_kg is not None
                and shipment.actual_weight_kg > HEAVY_CARGO_APPROVAL_THRESHOLD_KG
            ):
                reasons.append(
                    "actual shipment weight exceeds "
                    f"{HEAVY_CARGO_APPROVAL_THRESHOLD_KG:g} kg"
                )
            elif state.get("heavy_cargo_flagged") is True:
                reasons.append("shipment is flagged for heavy-cargo review")
            if reasons:
                decision = interrupt({
                    "type": "booking_approval",
                    "pending_action": booking_call,
                    "reasons": reasons,
                    "message": (
                        "Operator approval is required before booking: "
                        + "; ".join(reasons)
                        + "."
                    ),
                })
                if isinstance(decision, dict) and decision.get("approved") is True:
                    return {
                        "pending_action": booking_call,
                        "approved": True,
                        "operator_approval_status": "approved",
                        "workflow_status": "approval_approved",
                    }

                call_id = booking_call.get("id") or "rejected-booking"
                rejection = {
                    "status": "REJECTED",
                    "error": "operator_approval_rejected",
                    "message": "Operator approval was rejected. Pickup was not booked.",
                }
                return {
                    "messages": [
                        ToolMessage(
                            content=json.dumps(rejection, ensure_ascii=False),
                            tool_call_id=call_id,
                            name="book_pickup",
                        ),
                        AIMessage(content=rejection["message"]),
                    ],
                    "booking_result": rejection,
                    "pending_action": None,
                    "approved": False,
                    "operator_approval_status": "rejected",
                    "workflow_status": "rejected",
                }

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
            "operator_approval_status": "not_required",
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
        resumed_action_message = None
        if not calls and state.get("approved") is True and isinstance(pending_action, dict):
            resumed_call = {
                "name": pending_action.get("name"),
                "args": pending_action.get("args"),
                "id": f"approval_{uuid.uuid4().hex}",
            }
            calls = [resumed_call]
            resumed_action_message = AIMessage(content="", tool_calls=calls)
        context = _build_execution_context(state)

        tool_messages: list[ToolMessage] = []
        serviceability_results = copy.deepcopy(state.get("serviceability_results") or {})
        pricing_result = state.get("pricing_result")
        pricing_request = state.get("pricing_request")
        booking_result = state.get("booking_result")
        whatsapp_result = state.get("whatsapp_result")
        workflow_status = state.get("workflow_status") or "calling_tools"
        operator_approval_status = state.get("operator_approval_status") or "not_required"
        shipment_details = state.get("shipment_details") or {}
        booking_requested = state.get("booking_requested") is True

        for idx, call in enumerate(calls):
            call_id = call.get("id") or f"call_{idx}"
            call_name = str(call.get("name", ""))
            raw_args = call.get("args")
            args = raw_args if isinstance(raw_args, dict) else {}
            blocked = _check_graph_tool_prerequisites(
                call_name,
                args,
                shipment_details=shipment_details,
                booking_requested=booking_requested,
                serviceability_results=serviceability_results,
                pricing_result=pricing_result,
                pricing_request=pricing_request,
                booking_result=booking_result,
            )
            raw_outcome = (
                blocked
                if blocked is not None
                else execute_tool_call_safely(call, tool_map, context)
            )
            safe_outcome = _sanitize_tool_outcome(raw_outcome)

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(safe_outcome, ensure_ascii=False),
                    tool_call_id=call_id,
                    name=call_name,
                )
            )

            if call_name == "check_pincode_serviceability":
                pin = str(args.get("pincode", "")).strip()
                if pin:
                    serviceability_results[pin] = safe_outcome
                    if (
                        safe_outcome.get("serviceable") is True
                        and not safe_outcome.get("error")
                    ):
                        workflow_status = "checking_serviceability"
                    elif safe_outcome.get("status") == "ERROR":
                        workflow_status = "error"
                    else:
                        workflow_status = "unserviceable"
            elif call_name == "calc_shipping_rate":
                if "error" not in safe_outcome and safe_outcome.get("status") != "BLOCKED":
                    pricing_result = safe_outcome
                    pricing_request = {
                        key: args.get(key)
                        for key in (
                            "weight_kg",
                            "length_cm",
                            "width_cm",
                            "height_cm",
                            "zone",
                        )
                    }
                    pricing_request["is_oda"] = args.get("is_oda", False)
                    pricing_request["cod_amount"] = args.get("cod_amount", 0.0)
                    workflow_status = "quoted"
                else:
                    pricing_result = None
                    pricing_request = None
                    if safe_outcome.get("error") == "unserviceable_pincode":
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
            elif call_name == "send_whatsapp_template":
                whatsapp_result = safe_outcome
                if safe_outcome.get("status") == "SUCCESS":
                    workflow_status = "booked" if booking_result else "quoted"
                elif (
                    isinstance(booking_result, dict)
                    and booking_result.get("status") == "CONFIRMED"
                ):
                    workflow_status = "booked"
                elif _verified_quote_matches(
                    shipment_details,
                    pricing_result,
                    pricing_request,
                    serviceability_results,
                ):
                    workflow_status = "quoted"
            elif safe_outcome.get("status") == "ERROR":
                workflow_status = "error"
            elif safe_outcome.get("status") == "BLOCKED":
                workflow_status = (
                    "unserviceable"
                    if safe_outcome.get("error") == "unserviceable_pincode"
                    else "error"
                )

        return {
            "messages": (
                [resumed_action_message] if resumed_action_message is not None else []
            )
            + tool_messages,
            "serviceability_results": serviceability_results,
            "pricing_result": pricing_result,
            "pricing_request": pricing_request,
            "booking_result": booking_result,
            "whatsapp_result": whatsapp_result,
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
        if any(
            call.get("name") == "book_pickup" or call.get("name") in needs_approval
            for call in calls
        ):
            return "approval"
        return "tools"
    return "__end__"


def route_after_approval(state: AgentState) -> Literal["tools", "__end__"]:
    """Stop at END while waiting for human approval; otherwise run tools."""
    if state.get("workflow_status") == "rejected":
        return "__end__"
    if state.get("approved") is True:
        return "tools"
    return "__end__" if state.get("pending_action") else "tools"
