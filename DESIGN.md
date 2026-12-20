# SVC-18 Agent Design

## 1. System Overview

The B2B Courier Pickup Booking & Rate Quote Agent helps franchise staff and B2B shippers collect shipment details, check whether the fictional pickup and delivery locations are mock-serviceable, calculate an estimate in INR, obtain customer acceptance, apply human approval for exceptional shipments, and create a simulated pickup booking.

The target workflow is:

`collect details -> check serviceability -> calculate quote -> confirm acceptance -> human approval if required -> check slot -> create demo booking`

### Implementation status

| Component | Status |
|---|---|
| Generic LangGraph chat graph with `agent`, `approval`, and `tools` nodes | **Implemented** |
| LangGraph state with message history and generic approval fields | **Implemented** |
| FastAPI chat and approval endpoints | **Implemented** |
| Synthetic pincode, rate-card, pickup-slot, and scenario datasets | **Implemented** |
| Courier-specific nodes (`collect_details`, `check_serviceability`, `calculate_rate`, `confirm_booking`, `book_pickup`) | **Planned** |
| Courier-specific state fields and conditional routing | **Planned** |
| Pincode, chargeable-weight, rate, slot, and booking tools | **Planned** |
| Real courier coverage, pricing, slot inventory, or booking APIs | **Not present; not planned for this prototype** |

The current `app/graph.py` is a reusable prototype. It should not be described as the final courier workflow until the planned courier-specific nodes and tools are implemented.

All pincode identifiers, rates, serviceability results, pickup inventory, and bookings are synthetic. This design does not claim real carrier coverage or prices.

## 2. Agent State

### Implemented state

The current `app/state.py` implements the following fields:

| Field | Status | Purpose |
|---|---|---|
| `messages` | **Implemented** | LangChain chat history using `add_messages`, so new messages are appended. |
| `pending_action` | **Implemented (generic prototype)** | Stores a tool call waiting for the generic human approval mechanism. |
| `approved` | **Implemented (generic prototype)** | Set by the prototype approval endpoint or CLI to allow a pending tool call. |

These generic fields support the example `send_message` tool. They are not yet the courier approval contract described below.

### Planned courier state

The following fields are defined by the intended SVC-18 workflow, but are **not present in the current `app/state.py`**:

| Field | Purpose | Initial or expected value |
|---|---|---|
| `pickup_pincode` | Fictional pickup-location identifier supplied by the customer. | `null` until collected and validated. |
| `delivery_pincode` | Fictional destination identifier supplied by the customer. | `null` until collected and validated. |
| `weight_kg` | Actual package weight in kilograms. | `null` until collected; must be positive. |
| `dimensions` | Package dimensions in a documented unit, such as centimetres. | `null` or an object containing `length`, `width`, and `height`. |
| `chargeable_weight` | Greater of actual weight and calculated volumetric weight, after the configured mock rounding/slab rule. | `null` until calculated. |
| `zone` | Destination zone selected from the mock pincode dataset. | `null` until serviceability lookup succeeds. |
| `quoted_amount` | Final mock quote total in INR. | `null` until the rate calculation succeeds. |
| `quote_breakdown` | Structured quote components, such as base charge, additional-weight charge, fuel surcharge, COD fee, GST, and total. | `null` or an empty structure until calculated. |
| `cod_amount` | COD amount to collect in INR; zero or absent means no COD. | `0` or `null`, subject to the final schema. |
| `booking_id` | Identifier for a successful demo booking only. | `null` until a booking is confirmed. |
| `pickup_slot` | Selected synthetic slot identifier/date/time window. | `null` until slot selection succeeds. |
| `requires_approval` | Whether this shipment crosses an operator approval threshold. | `False` until threshold evaluation; becomes `True` for COD above ₹50,000 or weight above 50 kg. |
| `approval_status` | Courier approval state: `not_required`, `pending`, `approved`, or `rejected`. | `not_required` or `pending` after the threshold is evaluated. |
| `status` | Current workflow state, for example `collecting_details`, `unserviceable`, `quote_pending_customer`, `awaiting_operator_approval`, `booked`, `rejected`, or `error`. | `collecting_details` at the start. |

The planned state should continue to retain `messages` for conversation history. It may also retain generic prototype fields such as `pending_action` and `approved` for compatibility, but the courier workflow should use `requires_approval` and `approval_status` as the authoritative approval contract.

## 3. LangGraph Nodes

The following nodes are **planned**; they do not currently exist by these names in `app/graph.py`.

| Node | Responsibility |
|---|---|
| `collect_details` | Collect pickup pincode, delivery pincode, actual weight, dimensions, COD amount if applicable, and pickup preference. Preserve already supplied values and ask only for missing or invalid values. |
| `check_serviceability` | Validate pincode format and call the mock pincode serviceability checker for pickup and destination. Stop the flow for missing records or mock ODA/unserviceable results. |
| `calculate_rate` | Call the chargeable-weight calculator and rate tool, match the destination zone to the synthetic rate card, and produce `chargeable_weight`, `zone`, `quoted_amount`, and `quote_breakdown`. |
| `confirm_booking` | Present the quote and pickup details, obtain a customer accept/reject decision, and evaluate the mandatory approval thresholds. |
| `book_pickup` | Check the selected synthetic slot for remaining capacity and create a demo booking result, setting `booking_id` only after success. |

## 4. Tools

These tools are **planned** and are not currently registered in `app/tools/__init__.py`. The existing `lookup_record` and `send_message` example tools must not be presented as courier tools.

| Planned tool | Role | Approximate inputs | Expected result |
|---|---|---|---|
| Pincode serviceability checker | Validate a pickup/delivery pincode and read mock coverage and zone data from `data/pincodes.csv`. | Pickup pincode and delivery pincode. | Validity, serviceability, mock zone, ODA flag, and transit estimate. |
| Chargeable weight calculator | Use the configured mock volumetric divisor and dimensions unit to calculate volumetric weight, then take the greater of actual and volumetric weight. | Actual weight and dimensions. | `chargeable_weight` and calculation details. |
| Rate calculation tool | Read the synthetic rate card and calculate deterministic INR components for the destination zone. | Zone, chargeable weight, and COD amount. | `quoted_amount` and itemized `quote_breakdown`. |
| Pickup slot availability checker | Read `data/pickup_slots.csv` and return slots that are available and have remaining capacity. | Requested date or all candidate dates. | Available mock slots and capacity. |
| Booking creation tool | Recheck the chosen mock slot and create a demo booking result. | Shipment details and selected slot. | Success plus `booking_id`, or a controlled failure. |

Python must perform all weight and price arithmetic; the LLM must not calculate or invent an amount. The tools must use the repository's synthetic CSV data and must not call a real courier API.

## 5. Routing and Conditional Edges

### Missing details

After `collect_details`, route back to the same node whenever a required value is missing or invalid. The node should ask only for the missing or corrected values. Routing can continue to `check_serviceability` only after pickup pincode, delivery pincode, actual weight, dimensions, and COD/no-COD information are complete.

### Pincodes invalid or unserviceable

`check_serviceability` validates both identifiers. Malformed, unknown, or mock-unserviceable pincodes set `status` to `unserviceable` or an appropriate validation status and return a clear explanation. The graph should not call `calculate_rate` or `book_pickup`. It may loop back to `collect_details` if the user provides corrected values; otherwise it ends.

### Quote accepted or rejected

After `calculate_rate`, `confirm_booking` presents the quote and waits for the customer decision:

- **Accepted:** evaluate `requires_approval`.
- **Rejected:** set `approval_status = "not_required"` if no approval is needed and set `status = "rejected"`; end without slot reservation or booking.

### Human approval required

Before booking, `confirm_booking` sets `requires_approval = True` and `approval_status = "pending"` when COD exceeds ₹50,000 or actual weight exceeds 50 kg. The graph pauses and does not call slot or booking tools until an operator decision exists.

- **Approved:** set `approval_status = "approved"` and continue to slot/booking checks.
- **Rejected:** set `approval_status = "rejected"` and `status = "rejected"`; end without creating a booking.
- **Pending:** keep `status = "awaiting_operator_approval"` and wait.

If neither threshold is exceeded, set `requires_approval = False`, `approval_status = "not_required"`, and continue directly to `book_pickup`.

### Booking succeeds or fails

`book_pickup` rechecks the selected slot:

- **Available and booking succeeds:** set `status = "booked"` and provide the `booking_id`.
- **No remaining capacity or selection invalid:** offer another available synthetic slot and return to `confirm_booking` or a dedicated slot-selection loop, without creating a booking.
- **Booking operation fails:** set `status = "error"`, do not fabricate a `booking_id`, and explain the failure while retaining request details for recovery.

## 6. Human-in-the-Loop Approval

Human operator approval is mandatory when either condition is true:

- `cod_amount > 50000`
- `weight_kg > 50`

The comparison is strict: exactly ₹50,000 or exactly 50 kg does not exceed the threshold. The operator gate is independent of customer quote acceptance.

### Approval path

1. Customer accepts the quote.
2. The graph evaluates the thresholds.
3. If a threshold is exceeded, set `requires_approval = True` and `approval_status = "pending"`.
4. Set `status = "awaiting_operator_approval"` and pause before `book_pickup`.
5. The operator approves: set `approval_status = "approved"` and continue.
6. The operator rejects: set `approval_status = "rejected"`, explain that the booking cannot proceed, and end.

The generic prototype currently has an approval mechanism based on `pending_action` and `approved`; its example risky action is `send_message`. That mechanism is separate from the planned courier threshold gate and should not be described as an implemented COD or weight approval rule.

## 7. LangGraph Diagram

```mermaid
flowchart TD
    START([START]) -->|Initialize AgentState| CD[collect_details]
    CD -->|messages + collected fields| MISSING{Required details valid and complete?}
    MISSING -->|No / missing or invalid| CD
    MISSING -->|Yes| CS[check_serviceability]

    CS -->|Pincode serviceability checker| SVC{Pickup and delivery mock-serviceable?}
    SVC -->|Invalid or unserviceable| INVALID[Explain invalid or unserviceable result]
    INVALID --> CORRECT{Customer provides corrected details?}
    CORRECT -->|Yes| CD
    CORRECT -->|No| END([END])

    SVC -->|Yes| CR[calculate_rate]
    CR -->|Chargeable weight calculator| CW[Calculate chargeable weight]
    CW -->|Rate calculation tool| QUOTE[Set zone, quoted_amount, quote_breakdown]
    QUOTE --> CB[confirm_booking]
    CB -->|Present quote| ACCEPT{Customer accepts quote?}
    ACCEPT -->|Reject| REJECT[status = rejected]
    REJECT --> END
    ACCEPT -->|Accept| THRESHOLD{COD > ₹50,000 or weight > 50 kg?}

    THRESHOLD -->|No| BP[book_pickup]
    THRESHOLD -->|Yes| AP[Operator approval checkpoint]
    AP -->|approval_status = pending| WAIT{Operator decision?}
    WAIT -->|Pending| WAIT
    WAIT -->|Approve| APPROVED[approval_status = approved]
    APPROVED --> BP
    WAIT -->|Reject| OPREJECT[approval_status = rejected]
    OPREJECT --> END

    BP -->|Pickup slot availability checker| SLOT{Selected slot available?}
    SLOT -->|No| ALT[Offer another mock slot]
    ALT --> CB
    SLOT -->|Yes| BCT[Booking creation tool]
    BCT --> RESULT{Booking result?}
    RESULT -->|Success| BOOKED[Set booking_id and status = booked]
    BOOKED --> END
    RESULT -->|Failure| ERROR[status = error; no booking_id]
    ERROR --> END
```

## 8. Technology Stack

### Implemented

- **Python:** application, state, tools, synthetic data generation, tests, and API logic.
- **LangGraph:** graph execution, message state, conditional routing, and memory checkpoints in the prototype.
- **LangChain / LangChain Core:** chat messages, tool definitions, tool binding, and the generic tool node.
- **FastAPI:** HTTP `/health`, `/chat`, and `/approve` endpoints.
- **Pydantic:** API request and response validation.
- **CSV-based synthetic datasets:** fictional pincodes, zone rates, and pickup-slot availability.
- **pytest:** unit and graph tests for the generic prototype.

### Planned

- Courier-specific LangGraph nodes and conditional edges.
- Courier-specific typed state fields.
- Pincode lookup, chargeable-weight calculation, deterministic rate calculation, slot availability, and booking tools.
- Explicit persisted human approval for COD and weight thresholds.
- Additional unit and integration tests for serviceability, weight boundaries, quote boundaries, approval, slots, and failures.

No real carrier API, live courier database, or production booking integration is implemented or assumed.
