"""Transactional WhatsApp template messaging tool for SVC-18.

Uses fixed, predefined templates and a mock provider by default so development
and tests never send real WhatsApp messages or consume API credits.
"""
from collections.abc import Callable
import os
import re
from typing import Any
import uuid

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

_PHONE_CLEAN_RE = re.compile(r"[\s\-()]")
_INDIAN_MOBILE_RE = re.compile(r"^(?:\+91|91)?([6-9]\d{9})$")

# Fixed, predefined transactional templates. Arbitrary message bodies are disallowed.
TEMPLATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "booking_confirmation": (
        "Hello {customer_name}, your courier pickup has been confirmed. "
        "Booking ID: {booking_id}. AWB: {awb}. Pickup slot: {slot}.",
        ("customer_name", "booking_id", "awb", "slot"),
    ),
    "rate_quote": (
        "Hello {customer_name}, your courier shipping quote is INR {total_rate}. "
        "Chargeable weight: {chargeable_weight} kg.",
        ("customer_name", "total_rate", "chargeable_weight"),
    ),
    "tracking_update": (
        "Hello {customer_name}, your shipment {awb} has a new status: {shipment_status}.",
        ("customer_name", "awb", "shipment_status"),
    ),
}

SenderCallable = Callable[[str, str, str], dict[str, Any]]


def _normalize_recipient_phone(phone: Any) -> str:
    if not isinstance(phone, str):
        raise ValueError("recipient_phone must be a string.")
    cleaned = _PHONE_CLEAN_RE.sub("", phone.strip())
    match = _INDIAN_MOBILE_RE.fullmatch(cleaned)
    if not match:
        raise ValueError("recipient_phone must be a valid 10-digit Indian mobile number.")
    return f"+91{match.group(1)}"


def _render_template(template_name: str, parameters: dict[str, Any]) -> str:
    if not isinstance(template_name, str) or template_name.strip() not in TEMPLATES:
        allowed = ", ".join(sorted(TEMPLATES))
        raise ValueError(f"Unsupported template '{template_name}'. Allowed templates: {allowed}.")
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be a dictionary.")

    key = template_name.strip()
    template_body, required_fields = TEMPLATES[key]

    missing: list[str] = []
    safe_values: dict[str, str] = {}
    for field in required_fields:
        raw = parameters.get(field)
        if raw is None or str(raw).strip() == "":
            missing.append(field)
        else:
            safe_values[field] = str(raw).strip()

    if missing:
        raise ValueError(f"Missing required template parameter(s): {', '.join(missing)}.")

    # format_map substitutes only the allow-listed keys; extra keys cannot override templates.
    return template_body.format_map(safe_values)


def _mock_whatsapp_sender(recipient: str, template_name: str, message: str) -> dict[str, Any]:
    """Mock WhatsApp provider adapter. Does not send real messages or call external APIs."""
    return {
        "message_id": f"MSG-{uuid.uuid4().hex[:12].upper()}",
        "provider": "mock",
    }


def _scrub_secrets(text: str) -> str:
    """Ensure credentials from environment variables never appear in error messages."""
    scrubbed = text
    for env_name in ("WHATSAPP_TOKEN", "PHONE_NUMBER_ID"):
        secret = os.getenv(env_name, "").strip()
        if secret and secret in scrubbed:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")
    return scrubbed


def _get_provider_config() -> dict[str, str]:
    """Read optional WhatsApp Cloud API credentials from environment without logging them."""
    return {
        "token": os.getenv("WHATSAPP_TOKEN", "").strip(),
        "phone_number_id": os.getenv("PHONE_NUMBER_ID", "").strip(),
    }


def send_template_message(
    recipient_phone: str,
    template_name: str,
    parameters: dict[str, Any],
    *,
    sender: SenderCallable | None = None,
) -> dict[str, Any]:
    """Validate and send a fixed transactional WhatsApp template message.

    Uses the mock provider by default. Missing ``WHATSAPP_TOKEN`` or
    ``PHONE_NUMBER_ID`` environment variables do not break mock mode.

    Args:
        recipient_phone: Valid 10-digit Indian mobile number (optional ``+91``/``91`` prefix).
        template_name: One of ``booking_confirmation``, ``rate_quote``, ``tracking_update``.
        parameters: Dictionary containing all required template fields. Extra keys are ignored.
        sender: Optional injectable provider callable for testing or future Cloud API adapter.

    Returns:
        Structured dict with ``status``, ``message_id``, ``recipient``,
        ``template_name``, ``provider``, and formatted ``message`` on success,
        or ``status`` and ``message`` on validation/provider failure.
    """
    try:
        recipient = _normalize_recipient_phone(recipient_phone)
        clean_template = template_name.strip() if isinstance(template_name, str) else ""
        formatted_message = _render_template(clean_template, parameters)
    except ValueError as exc:
        return {"status": "INVALID_INPUT", "message": str(exc), "provider": "mock"}

    # Read configuration so future real-provider adapters can inspect it safely.
    _ = _get_provider_config()
    dispatch = sender or _mock_whatsapp_sender

    try:
        provider_result = dispatch(recipient, clean_template, formatted_message)
        message_id = str(provider_result["message_id"])
        provider = str(provider_result.get("provider", "mock"))
    except Exception as exc:
        return {
            "status": "ERROR",
            "message": f"WhatsApp provider failed: {_scrub_secrets(str(exc))}",
            "provider": "mock",
        }

    return {
        "status": "SUCCESS",
        "message_id": message_id,
        "recipient": recipient,
        "template_name": clean_template,
        "provider": provider,
        "message": formatted_message,
    }


def send_bulk_whatsapp_templates(
    recipients: list[str],
    template_name: str,
    parameters: dict[str, Any],
    *,
    operator_approved: bool = False,
    sender: SenderCallable | None = None,
) -> dict[str, Any]:
    """Send a template to multiple recipients only with explicit operator approval."""
    if operator_approved is not True:
        return {
            "status": "APPROVAL_REQUIRED",
            "message": "Bulk WhatsApp messaging requires explicit operator approval.",
        }
    if not isinstance(recipients, list) or not recipients:
        return {
            "status": "INVALID_INPUT",
            "message": "recipients must be a non-empty list of phone numbers.",
        }

    results = [
        send_template_message(phone, template_name, parameters, sender=sender)
        for phone in recipients
    ]
    return {
        "status": "COMPLETED",
        "total": len(results),
        "results": results,
    }


@tool
def send_whatsapp_template(
    recipient_phone: str,
    template_name: str,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Send a fixed transactional WhatsApp template notification (mock provider in dev).

    Allowed templates: ``booking_confirmation``, ``rate_quote``, ``tracking_update``.
    Required ``parameters`` by template:
    - ``booking_confirmation``: ``customer_name``, ``booking_id``, ``awb``, ``slot``
    - ``rate_quote``: ``customer_name``, ``total_rate``, ``chargeable_weight``
    - ``tracking_update``: ``customer_name``, ``awb``, ``shipment_status``
    Arbitrary message bodies are not permitted. Does not claim real delivery in mock mode.
    """
    return send_template_message(
        recipient_phone=recipient_phone,
        template_name=template_name,
        parameters=parameters,
    )
