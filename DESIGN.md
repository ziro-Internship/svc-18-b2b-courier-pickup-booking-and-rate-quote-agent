# SVC-18 B2B Courier Pickup Booking & Rate Quote Agent

## Document Scope

This document describes the intended courier booking and rate-quote workflow and the implementation status of each component. It covers the planned SVC-18 behavior without implying that planned tools or integrations already exist.

The repository contains synthetic/mock datasets only. Pincodes, zones, ODA flags, transit estimates, rates, percentages, pickup slots, customer scenarios, and booking records must not be presented as verified real courier data.

## 1. State Definition – AgentState

The courier AgentState is expected to retain shipment information throughout the conversation. LangGraph maintains state between conversation turns by threading invocation through a state/checkpoint keyed by a conversation or thread identifier. The current implementation does this with `messages`, `pending_action`, and `approved`, while the courier-specific fields below remain planned.

| Field | Type | Purpose | Implementation status |
|---|---|---|---|
| `pickup_pincode` | String or `null` | Fictional pickup-location identifier supplied by the shipper. | **Planned** |
| `delivery_pincode` | String or `null` | Fictional destination identifier used for zone and mock serviceability lookup. | **Planned** |
| `actual_weight` | Number or `null` | Measured package weight in kilograms. | **Planned** |
| `dimensions` | Object or `null` | Package dimensions with `length`, `width`, and `height`, in a configured unit such as centimetres. | **Planned** |
| `chargeable_weight` | Number or `null` | Maximum of actual weight and volumetric weight after the configured mock calculation and rounding rule. | **Planned** |
| `cod_amount` | Number | Requested COD collection amount in INR; zero or absent means no COD. | **Planned** |
| `quoted_rate` | Number or `null` | Final mock quotation amount in INR. | **Planned** |
| `booking_id` | String or `null` | Identifier created only after a successful demo booking. | **Planned** |
| `requires_approval` | Boolean | `true` when COD, weight, or a custom/negotiated rate requires operator review. | **Planned** |

The current source also implements a generic `messages` field using LangGraph's `add_messages` reducer. The existing `pending_action` and `approved` fields provide a prototype tool-approval mechanism, but they are not the courier-specific approval state requested for this design.

When a complete implementation is added, missing or invalid fields should remain in state while the graph asks for corrections. The graph should not reset known values when another turn supplies only one piece of missing information.

## 2. Tools Inventory

### 2.1 `check_pincode_serviceability`

**Status:** **Planned.** The repository does not implement this tool and has no serviceability function with this name.

- **Purpose:** Validate pickup and delivery pincode identifiers and determine whether the synthetic locations are mock-serviceable.
- **Inputs:**
  - `pickup_pincode`
  - `delivery_pincode`
- **Outputs:**
  - Pincode validity result
  - Mock serviceability status
  - Pickup and delivery ODA status
  - Destination delivery zone
  - Optional mock transit estimate
- **Data source:** A database lookup is the planned design. Until that exists, only the repository's synthetic `data/pincodes.csv` may be used. It must not be described as a real courier database or live verification.

The tool should distinguish an invalid format, an unknown pincode, and an ODA or unserviceable result. It should not continue to rate calculation when either pincode fails.

### 2.2 `calc_shipping_rate`

**Status:** **Planned.** No named shipping-rate tool or deterministic rate calculation is implemented in the existing source.

- **Purpose:** Calculate a deterministic mock shipping quotation in Python.
- **Inputs:**
  - `delivery_pincode` or destination zone
  - `actual_weight`
  - `dimensions`
  - `cod_amount`
  - Optional custom/negotiated rate flag and authorized approved rate
- **Outputs:**
  - `chargeable_weight`
  - `quoted_rate`
  - Itemized pricing breakdown
- **Calculation responsibilities:**
  - Compare actual weight with volumetric weight
  - Select the applicable zone-based rate slab
  - Apply fuel surcharge
  - Apply GST
  - Apply COD fees or charges only if defined in configured mock settings
  - Return consistent rounded monetary values

**Hard rule:** The LLM must **never** perform pricing calculations. All arithmetic must run in plain Python code in this tool or a dedicated Python helper called by the tool. The LLM may collect values, explain the configured rules, and coordinate the workflow, but it must not create or modify prices.

### 2.3 `book_pickup`

**Status:** **Planned.** The repository has no pickup-booking tool or booking persistence.

- **Purpose:** Create a demo pickup booking after acceptance and any required human approval.
- **Inputs:**
  - Pickup pincode
  - Delivery pincode
  - Weight and dimensions
  - COD amount
  - Quoted rate
  - Selected pickup slot
- **Outputs:**
  - Booking success or failure
  - Demo `booking_id`
  - AWB placeholder
  - Stored booking details
- **Behavior:** The tool should recheck slot availability if slot inventory is part of the implementation, create a record in the planned demo database or file store, and return a generated placeholder AWB. It must not claim that a real AWB was issued.

No real courier API or booking database integration is implemented.

### 2.4 `send_whatsapp_template`

**Status:** **Planned.** The source contains only a demo `send_message` tool, which prints a demo-only message and does not send WhatsApp, SMS, email, or any real notification.

- **Purpose:** Send template-based courier messages through a future channel integration.
- **Inputs:**
  - Recipient identifier
  - Template name or message type
  - Template variables such as quotation amount, pickup details, booking ID, AWB placeholder, and tracking or label information
- **Outputs:**
  - Delivery or submission status
  - Provider message identifier if a real integration is later added
- **Supported message purposes:**
  - Send quotation messages
  - Send booking confirmations
  - Send shipping label or AWB information

No WhatsApp integration or external messaging service is implemented. The existing `send_message` example is a demonstration tool and must not be represented as WhatsApp support.

### Existing Tools in the Repository

The current implementation registers `lookup_record` and `send_message` as example tools. `lookup_record` searches `data/sample.json`; `send_message` returns a demo string. Neither implements a courier workflow or any of the four tools above.

## 3. Graph Flow

```mermaid
graph TD
    A[Collect Details] -->|Missing info| A
    A -->|Details complete| B[Check Serviceability]
    B --> C[Calculate Rate]
    C --> D{High COD or Heavy Cargo or Custom Rate?}
    D -->|Yes| E[Human Approval Node]
    D -->|No| F[Confirm & Book Pickup]
    E -->|Approved| F
    E -->|Rejected| X[Stop / Notify Rejection]
    F --> G[Send WhatsApp Confirmation]
    G --> H[END]
```

### Node and route descriptions

- **Collect Details:** Requests and preserves pickup pincode, delivery pincode, actual weight, dimensions, COD amount, and any custom-rate request. If required information is missing or invalid, the graph loops back to this node and asks only for corrected or missing values.
- **Check Serviceability:** Calls `check_pincode_serviceability` in the planned implementation. It validates both pincodes, checks serviceability and ODA status, and obtains the mock destination zone. Invalid or unserviceable locations stop or loop back to collection rather than proceeding to pricing.
- **Calculate Rate:** Calls `calc_shipping_rate`, a Python-only deterministic calculation tool. It computes chargeable weight and applies the destination zone, configured rate slabs, fuel surcharge, GST, and any configured COD fees.
- **High COD / Heavy Cargo / Custom Rate:** A conditional route evaluates approval. It returns `true` for COD above ₹50,000, actual weight above the configured franchise threshold, or a custom or negotiated contract rate.
- **Human Approval Node:** Pauses the graph for operator review. The operator may approve or reject the shipment or custom rate.
- **Confirm & Book Pickup:** Runs only after customer quote confirmation and, when required, operator approval. It calls `book_pickup` in the planned implementation, rechecks slot availability where implemented, and stores the demo booking.
- **Send WhatsApp Confirmation:** Calls `send_whatsapp_template` only after a successful planned booking. It sends or attempts to send a template containing booking and AWB-placeholder information.
- **END:** The graph terminates after success or after a controlled stop/rejection/failure.

## 4. Human-in-the-Loop (HITL) Checkpoints

Operator approval is mandatory when any one of these conditions is met:

1. COD amount exceeds ₹50,000.
2. Actual package weight exceeds the configured franchise threshold, such as 50 kg.
3. A custom or negotiated contract rate is requested.

For weight, the threshold must come from explicit configuration rather than being invented in code or the LLM prompt. The example 50 kg threshold applies only when it is configured.

### Pause and resume

After the customer accepts the quote and the graph detects an approval condition, it sets `requires_approval = true` and pauses at the Human Approval Node. It must not call `book_pickup`, reserve a slot, or generate a confirmed booking while review is pending.

The proposed graph state should retain the complete request and quote while waiting. An approved request resumes at Confirm & Book Pickup. A rejected request follows the rejection path and does not create or confirm a booking.

### Rejection path

When an operator rejects the request:

- Record the pending request as rejected.
- Set `requires_approval = true` and retain a rejected approval status if that field is added.
- Notify the customer or operator that the request could not proceed.
- Do not create a booking ID or AWB placeholder.
- End the graph without attempting a pickup reservation.

The current repository has an implemented generic approval mechanism for demo tool calls. It uses `pending_action`, `approved`, and an `/approve` API, but it does not implement COD, weight, or custom-rate approval rules. That mechanism must not be cited as a functioning courier HITL implementation.

## 5. Pricing Rules

### Chargeable weight

The chargeable weight is the maximum of the actual weight and volumetric weight:

```text
chargeable_weight = max(actual_weight, volumetric_weight)
```

### Volumetric weight

For dimensions measured in centimetres, the calculation shape is:

```text
volumetric_weight = (length × width × height) / configured_volumetric_divisor
```

The dimensional unit and volumetric divisor must be explicit configuration. The repository does not establish a production volumetric divisor; no value should be guessed or presented as a carrier policy.

### Zone-based slabs

After selecting the destination zone, the Python rate tool must match the synthetic zone-rate record and apply the configured minimum weight, base rate, and additional-weight slabs. The existing `data/rate_card.csv` contains invented examples only.

### Fuel surcharge and GST

The Python rate tool applies the fuel surcharge percentage and GST percentage associated with the configured synthetic settings or zone record. It should calculate a complete itemized breakdown rather than asking the LLM to infer percentages or totals.

No actual courier production rates or taxes are included in this design. Any existing CSV values are demonstration values and must remain labelled as mock or synthetic.

### Responsibility split

- **Python:** performs dimensional conversion, chargeable-weight calculation, slab lookup, surcharge, COD fee, GST, and rounding.
- **LLM:** collects details, invokes tools, explains missing information and results, and coordinates the graph.
- **LLM prohibited action:** calculating, estimating, or inventing any charge or tax amount.

## 6. Error Handling and Data

### Invalid pincodes

The pincode tool should validate format and lookups. If a pincode is malformed or absent from the synthetic dataset, it should return a clear validation or not-found result. The graph should ask for the correct pincode and loop to collection instead of fabricating a zone or serviceability result.

### ODA checks

The serviceability tool should read the mock `is_oda` value for the relevant pincode. An ODA result must be shown as an actual synthetic-data limitation and may require a review or unsupported-service stop according to the final workflow rules. The graph must not claim real delivery coverage.

### Missing details

The Collect Details node must preserve known values and request only the missing or invalid fields. It must not call serviceability or pricing until pickup pincode, delivery pincode, actual weight, dimensions, and COD/no-COD information are complete.

### Pricing failures

If the configured volumetric divisor, zone record, rate-card record, or pricing setting is missing or invalid, the Python tool should return a controlled pricing error. The agent must not guess a divisor, percentage, zone, or amount. It should explain the failure and stop or offer a controlled retry.

### Booking failures

The `book_pickup` tool should report slot or persistence failures without creating a booking ID or AWB placeholder. A slot unavailable due to capacity should route back to slot selection or stop with a clear explanation. A booking persistence failure should be logged safely and presented to the user without implying success.

### WhatsApp notification failures

`send_whatsapp_template` must handle network, authentication, template, recipient, or provider failures when integrated. Quotation, booking, and label attempts should return failure details. A notification failure must not change or falsely reverse a successful demo booking state; it should be reported separately and retried through the approved channel strategy.

### Synthetic data disclaimer

The repository's CSV datasets are synthetic/mock data:

- `data/pincodes.csv` contains fictional pincode-like identifiers and invented zone, ODA, and transit values.
- `data/rate_card.csv` contains invented zone rates and mock percentages.
- `data/pickup_slots.csv` contains simulated capacity and availability.

These records are suitable for development and evaluation only. They are not verified real courier data and must not be used to make or claim real bookings.

## 7. Implementation Status

### Implemented in the existing source

- Python application and test structure
- LangGraph prototype graph with `agent`, `approval`, and `tools` nodes
- LangGraph message state with cross-turn message history and an in-memory checkpoint
- Generic `pending_action` and `approved` state fields
- Generic demo approval route for `send_message`
- FastAPI `/health`, `/chat`, and `/approve` endpoints
- Example `lookup_record` tool for `data/sample.json`
- Demo-only `send_message` tool that prints a message rather than sending it
- Synthetic CSV datasets and scenario JSON
- LangChain/LangGraph tool binding and demo graph tests

### Planned, not implemented

- The courier-specific `AgentState` fields listed in Section 1
- `check_pincode_serviceability`
- `calc_shipping_rate`
- `book_pickup`
- `send_whatsapp_template`
- Courier pincode/serviceability database lookup
- Deterministic CSV or database-backed zone pricing
- AWB generation or placeholder persistence
- Real pickup-slot reservations and booking records
- WhatsApp quotation, confirmation, and label/AWB notifications
- Mandatory COD, heavy-cargo, and custom-rate human approval rules
- Courier-specific LangGraph nodes and conditional routing

### Not present

- No real courier API integration
- No real WhatsApp provider integration
- No real database
- No live pincode verification
- No live courier pricing or tax calculation
- No real AWB issuance or pickup booking

No planned component should be described as implemented until corresponding source code and tests demonstrate that it exists.
