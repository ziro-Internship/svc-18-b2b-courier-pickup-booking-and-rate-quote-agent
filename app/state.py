"""The agent's state: everything the LangGraph workflow remembers (Day 9)."""
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # Chat history. add_messages appends new messages instead of replacing the list.
    messages: Annotated[list[BaseMessage], add_messages]
    # A risky action waiting for a human "yes" (Day 11), e.g. sending a message or high-risk booking.
    pending_action: dict[str, Any] | None
    # Set to True by trusted external state (human/channel) to let the pending action run.
    approved: bool
    # Structured shipment fields collected across conversation turns.
    shipment_details: dict[str, Any]
    # Names of required fields still missing before quoting or booking.
    missing_fields: list[str]
    # True only after the user explicitly requests a pickup booking.
    booking_requested: bool
    # Map of checked 6-digit pincode -> serviceability tool response dict.
    serviceability_results: dict[str, dict[str, Any]]
    # Latest deterministic pricing breakdown returned by calc_shipping_rate.
    pricing_result: dict[str, Any] | None
    # Exact validated inputs used for the latest calc_shipping_rate result.
    pricing_request: dict[str, Any] | None
    # Latest booking response returned by book_pickup.
    booking_result: dict[str, Any] | None
    # Latest transactional notification result returned by send_whatsapp_template.
    whatsapp_result: dict[str, Any] | None
    # Trusted external approval state: "not_required" | "pending" | "approved" | "rejected".
    operator_approval_status: str
    # Legacy threshold metadata; booking approval always uses the fixed 50 kg rule.
    heavy_cargo_threshold_kg: float | None
    # Explicit flag set externally when heavy cargo requires operator review.
    heavy_cargo_flagged: bool
    # High-level workflow status (e.g. "collecting_details", "unserviceable",
    # "quoted", "awaiting_approval", "booked", "error", "completed").
    workflow_status: str
