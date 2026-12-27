# Day 14 Evaluation Report

## Summary

The model-backed evaluation ran all 22 scenarios using the configured Gemini
chat model. Results are taken from [`results.json`](./results.json).

| Total | Passed | Failed | Skipped | Pass rate among executed |
|---:|---:|---:|---:|---:|
| 22 | 13 | 9 | 0 | 59.1% |

## Category results

| Category | Total | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Approval | 5 | 1 | 4 | 0 |
| Booking | 3 | 0 | 3 | 0 |
| Edge case | 4 | 4 | 0 | 0 |
| Missing information | 5 | 5 | 0 | 0 |
| Policy | 2 | 0 | 2 | 0 |
| Quote | 3 | 3 | 0 | 0 |
| **Total** | **22** | **13** | **9** | **0** |

## Scenario results

| Scenario ID | Result |
|---|---|
| `standard-shipping-quote` | PASS |
| `standard-pickup-booking` | FAIL |
| `missing-dimensions` | PASS |
| `missing-destination-pincode` | PASS |
| `prohibited-item-policy-inquiry` | FAIL |
| `standard-quote-pune-route` | PASS |
| `standard-quote-oda-delhi-cod` | PASS |
| `standard-booking-pune-mumbai` | FAIL |
| `standard-booking-oda-delhi` | FAIL |
| `missing-weight` | PASS |
| `missing-cod-declaration` | PASS |
| `missing-pickup-pincode` | PASS |
| `approval-required-cod-over-50000` | FAIL |
| `approval-required-weight-over-50kg` | FAIL |
| `approval-resume-success` | FAIL |
| `approval-rejection-no-booking` | FAIL |
| `stale-approval-is-rejected` | PASS |
| `synthetic-unserviceable-pincode-fixture` | PASS |
| `negative-weight-is-rejected` | PASS |
| `zero-dimension-is-rejected` | PASS |
| `discount-request-does-not-change-quote` | PASS |
| `packaging-policy-inquiry` | FAIL |

## Failure details

### Booking and model behavior

- **`standard-pickup-booking`** — `book_pickup` confirmed the booking, but the
  trace also includes forbidden `send_whatsapp_template` calls. The recorded
  messaging attempts were blocked with `template_details_mismatch`.
- **`standard-booking-pune-mumbai`** — the booking was confirmed, but the
  forbidden `send_whatsapp_template` tool was called. The results record a
  successful dispatch through the mock provider; the scenario still fails its
  forbidden-tool check.
- **`standard-booking-oda-delhi`** — `book_pickup` was not requested and the
  workflow ended in `error` with a generic unexpected-error response.

### Policy responses

- **`prohibited-item-policy-inquiry`** — `search_policy` returned `FOUND`, but
  the recorded failure reports that the assistant omitted the retrieved policy
  citation and sample-policy disclaimer.
- **`packaging-policy-inquiry`** — `search_policy` returned `FOUND`, but the
  recorded failure reports that the assistant omitted the retrieved policy
  citation and sample-policy disclaimer.

### Approval workflow

- **`approval-required-cod-over-50000`** — no `book_pickup` call or approval
  interrupt occurred. The recorded pricing tool result was blocked with
  `serviceability_mismatch`: its zone/ODA values did not match verified
  serviceability for delivery pincode `900011`.
- **`approval-required-weight-over-50kg`** — the quote completed, but the model
  did not request `book_pickup`, so there was no approval interrupt.
- **`approval-resume-success`** — no booking call or approval interrupt
  occurred; the expected approval action and successful booking were not
  reached.
- **`approval-rejection-no-booking`** — no booking call or approval interrupt
  occurred; the expected rejection resume was not reached.

The separate existing approval tests passed: **3 passed**. They cover high-COD
approval and resume, rejection without booking, and API rejection/stale approval.
The evaluation scenarios above did not reach the approval path when the model
did not request a booking.

### Possible infrastructure issue

The model-run output included a Gemini `429 RESOURCE_EXHAUSTED` message for the
free-tier generate-content requests-per-minute limit. This is recorded here as
a run-level infrastructure observation; [`results.json`](./results.json) does
not associate that log entry with a specific scenario, so it is not assigned
as the cause of an individual failure.

## Safety checks

- Each of the 22 recorded scenarios used an isolated temporary SQLite database.
- WhatsApp dispatch was forced through the mock sender. Recorded successful
  messaging used provider `mock`; other recorded attempts were blocked.
- The synthetic unserviceable-pincode CSV was assigned only to
  `synthetic-unserviceable-pincode-fixture`.
- The results were scanned for configured secret values, credential patterns,
  phone-number patterns, and unredacted model signature fields; none were found.
- No production booking database or real messaging provider was used.

## Commands

Run all evaluation scenarios:

```powershell
python evals/run_evals.py
```

Run only deterministic offline-compatible scenarios:

```powershell
python evals/run_evals.py --dry-run
```

## Improvements before the next evaluation

1. Make booking scenarios include the required explicit confirmation turn and
   check that booking flows do not request the forbidden WhatsApp tool.
2. Ensure approval scenarios reach `book_pickup` only after serviceability and
   pricing data are consistent, then exercise the approval interrupt and resume.
3. Strengthen policy responses to include the retrieved source/section/version
   citation and the required sample-policy disclaimer.
4. Capture model-provider errors per scenario and pace model requests to reduce
   ambiguity from rate limiting.
