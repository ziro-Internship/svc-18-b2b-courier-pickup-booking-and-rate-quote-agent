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
    # Map of checked 6-digit pincode -> serviceability tool response dict.
    serviceability_results: dict[str, dict[str, Any]]
    # Latest deterministic pricing breakdown returned by calc_shipping_rate.
    pricing_result: dict[str, Any] | None
    # Latest booking response returned by book_pickup.
    booking_result: dict[str, Any] | None
    # Trusted external approval state: "not_required" | "pending" | "approved" | "rejected".
    operator_approval_status: str
    # Optional explicitly configured heavy-cargo threshold in kg (never invented).
    heavy_cargo_threshold_kg: float | None
    # Explicit flag set externally when heavy cargo requires operator review.
    heavy_cargo_flagged: bool
    # High-level workflow status (e.g. "collecting_details", "unserviceable",
    # "quoted", "awaiting_approval", "booked", "error", "completed").
    workflow_status: str
