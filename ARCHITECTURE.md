# SVC-18 Agent Architecture

## Scope and implementation status

This document describes the intended courier booking workflow for SVC-18. The current repository has a LangGraph chat/tool prototype in `app/graph.py`; its present `AgentState` contains `messages`, `pending_action`, and `approved`. The courier-specific fields and nodes below are the planned workflow contract and should not be read as already implemented behavior.

All available project data is synthetic/mock data. In particular, pincode-like values are fictional identifiers, not verified Indian pincodes or evidence that a location is serviceable. The rate card and pickup availability are demonstration values only. No real courier rate or coverage claim is made here.

## AgentState fields

The workflow should keep the following values in its state as information is collected and checked. Until a value is confirmed or calculated, it may be absent or `null`.

| Field | Purpose |
| --- | --- |
| `pickup_pincode` | Fictional pickup-location identifier supplied by the customer. |
| `delivery_pincode` | Fictional destination identifier supplied by the customer; used for mock serviceability lookup and zone selection. |
| `weight_kg` | Parcel's measured actual weight in kilograms. |
| `dimensions` | Parcel dimensions, with `length`, `width`, and `height` and a documented unit (for example, centimetres). |
| `charged_weight` | Chargeable weight calculated as the greater of actual and volumetric weight, after applying the configured weight slab/rounding rule. |
| `zone` | Mock destination zone found in the synthetic pincode dataset. |
| `quote_breakdown` | Structured calculation details such as base charge, additional-weight charge, fuel surcharge, COD fee where applicable, GST, and total INR amount. |
| `cod_amount` | Requested cash-on-delivery collection amount in INR; zero or absent means no COD, subject to the implementation's schema. |
| `booking_id` | Identifier created only after a booking succeeds. |
| `pickup_slot` | Selected slot identifier/date/time window, after availability has been checked. |
| `requires_approval` | Boolean set when the COD or weight threshold requires operator approval. |
| `approval_status` | Approval state, such as `not_required`, `pending`, `approved`, or `rejected`. |
| `status` | Workflow status, for example `collecting_details`, `unserviceable`, `quote_pending_customer`, `awaiting_operator_approval`, `booked`, `rejected`, or `error`. |
| `messages` | Conversation history, including customer inputs and agent responses. |

## Graph nodes

| Node | Responsibility |
| --- | --- |
| `collect_details` | Ask for required pickup/delivery pincodes, actual weight, dimensions, COD amount if any, and pickup preference. Preserve known values and ask only for missing or invalid details. |
| `check_serviceability` | Validate pincode format and look up the pickup and delivery identifiers in the synthetic pincode dataset. Stop the booking path if either lookup fails or is marked out of delivery area under the mock rules. |
| `calculate_rate` | Compute volumetric and chargeable weight, find the destination zone's mock rate card, and build a transparent quote breakdown in INR. |
| `confirm_booking` | Present the quote and ask the customer to accept or reject it. If a threshold is met, request operator approval before committing a booking. |
| `book_pickup` | Verify the selected synthetic pickup slot still has capacity, then create a demo booking result and `booking_id`. If capacity is unavailable or the operation fails, report the error and return to slot selection or end safely. |

## Graph workflow

The normal path is:

`START → collect_details → check_serviceability → calculate_rate → confirm_booking → book_pickup → END`

Missing or malformed details route back to `collect_details`. Invalid or unknown mock pincodes and mock unserviceable results are explained to the customer; the graph does not continue to pricing or booking until corrected. After quoting, customer acceptance continues toward booking, while rejection ends the request without creating a booking. Operator approval is a separate decision from customer quote acceptance.

```mermaid
flowchart TD
    S([START]) --> C[collect_details]
    C --> D{Required details valid and complete?}
    D -- No: ask for missing or corrected details --> C
    D -- Yes --> V[check_serviceability]
    V --> P{Pincodes valid and mock-serviceable?}
    P -- No --> F[Explain invalid or unserviceable result]
    F --> R{Customer supplies corrected details?}
    R -- Yes --> C
    R -- No --> E([END])
    P -- Yes --> Q[calculate_rate]
    Q --> A[confirm_booking: present quote]
    A --> X{Customer accepts quote?}
    X -- No: reject --> E
    X -- Yes --> H{COD > ₹50,000 or weight > 50 kg?}
    H -- No --> B[book_pickup]
    H -- Yes --> O{Operator approves?}
    O -- No --> J[Set approval_status = rejected; explain]
    J --> E
    O -- Yes --> B
    B --> K{Selected pickup slot has capacity?}
    K -- No --> L[Offer another available mock slot]
    L --> A
    K -- Yes --> M[Create booking and booking_id]
    M --> E
    B --> Z[Booking error: report and retain request details]
    Z --> E
```

## Human-in-the-Loop approval

Operator approval is mandatory when **COD amount exceeds ₹50,000 OR actual package weight exceeds 50 kg**. Either condition independently triggers the approval gate; equality to a threshold does not exceed it. The agent should set `requires_approval` and `approval_status = "pending"`, explain why the request is waiting, and pause before creating the booking.

- **Approved:** set `approval_status = "approved"` and continue to pickup-slot and booking checks. Customer acceptance of the quote is still required.
- **Rejected:** set `approval_status = "rejected"`, tell the customer the request cannot proceed, and do not create a booking or consume pickup capacity.
- **No decision yet:** leave the request pending and do not call the booking operation.

The existing prototype has a generic tool approval mechanism (`pending_action`/`approved`), but these courier-specific thresholds and paths are requirements for the planned workflow, not current implemented checks.

## Business rules and synthetic data

The design uses the repository's mock datasets:

| Dataset | Intended use | Important limitation |
| --- | --- | --- |
| `data/pincodes.csv` | Mock pincode lookup, zone, ODA flag, and estimated transit days. | Fictional values; not verified serviceability or coverage. |
| `data/rate_card.csv` | Destination-zone rates and percentage fields for a demo quote. | Fictional INR amounts; not any carrier's price or tariff. |
| `data/pickup_slots.csv` | Mock dates, time windows, capacities, and booked counts. | Simulated inventory; not live availability. |

### Chargeable weight and quote

Calculate volumetric weight using the configured divisor and dimensions unit. For dimensions in centimetres, the common formula shape is `length × width × height ÷ volumetric_divisor`; the actual divisor must be explicitly configured for this mock system and must not be guessed from a real carrier policy. Then calculate:

`charged_weight = max(weight_kg, volumetric_weight_kg)`

Apply the synthetic rate card's minimum weight and additional-weight slab rules to `charged_weight`. Build the quote using the matched zone's base rate, additional slab charges, applicable mock fuel surcharge, COD fee if the shipment is COD, and the rate card's mock GST percentage. Keep each component in `quote_breakdown`, apply consistent rounding in code, and present the total as an estimate in INR (₹). Do not have the LLM perform or invent the arithmetic. If configuration needed for the formula or a rate lookup is missing, return a clear error rather than inventing a divisor, zone, or price.

### Pickup-slot availability

Offer only slots whose `status` is available and whose `booked_count` is less than `capacity`. Recheck the selected slot immediately before booking. The mock CSV does not provide transactional locking; a future live implementation must prevent two concurrent bookings from claiming the same remaining capacity.

## Error handling

- **Input validation:** check pincode shape, positive weight and dimensions, supported units, non-negative COD amount, and required fields. Explain the specific missing or invalid value and return to `collect_details`.
- **Missing data:** do not calculate a quote without the needed dimensions/weight or a matching zone/rate. Ask for the missing input or surface a configuration/data error.
- **Serviceability failure:** distinguish malformed identifiers, absent pincode records, and mock ODA/unserviceable results. Do not claim actual coverage or proceed to booking.
- **Customer rejection:** record the rejection/status and end without booking.
- **Approval rejection or pending approval:** do not book or reserve capacity; report the state clearly.
- **Slot unavailable:** show other available mock slots if present and let the customer choose again; recheck before committing.
- **Booking failure:** report that no confirmed booking was created, retain request details for recovery, and avoid showing a booking ID unless creation succeeded. Use a controlled retry or operator follow-up path rather than silently duplicating a booking.
- **Data or calculation errors:** log a safe diagnostic for developers, return a plain-language message, and do not fabricate a rate, serviceability result, or slot.

## Future improvements

- Implement the courier-specific `AgentState` fields, graph nodes, conditional edges, and persistence in the application.
- Add unit and integration tests for slab boundaries, volumetric weight, threshold equality, rejection, serviceability, and concurrent slot selection.
- Make the volumetric divisor, units, rounding, and surcharge ordering explicit configuration backed by documented mock rules.
- Replace CSV lookups with a database and atomic slot reservations when the project is ready for persistent multi-user use.
- Integrate real courier APIs and operational databases only with authorized credentials, documented carrier terms, secure secret storage, and verified serviceability/rates. Until then, all project datasets and results remain synthetic/mock and must not be presented as live courier information.
