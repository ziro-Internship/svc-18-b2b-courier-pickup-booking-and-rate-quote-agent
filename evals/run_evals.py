"""Run the JSON evaluation conversations against the SVC-18 LangGraph agent.

Run all cases with a configured model using ``python evals/run_evals.py``.
Use ``python evals/run_evals.py --dry-run`` to execute deterministic
missing-information cases offline and skip cases that require a tool-calling
model or Gemini policy embeddings.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph
from app.llm import OfflineLLM, get_llm
from app.policies.index import POLICY_DISCLAIMER
from app.tracing import flush_langfuse, with_langfuse_tracing
from app.tools import TOOLS
import app.tools.booking as booking_module
import app.tools.messaging as messaging_module
import app.tools.policy as policy_module
import app.tools.serviceability as serviceability_module

CASES_PATH = ROOT / "evals" / "test_cases.json"
RESULTS_PATH = ROOT / "evals" / "results.json"
SECRET_ENV_VARS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "ANTHROPIC_API_KEY",
    "MISTRAL_API_KEY",
    "COHERE_API_KEY",
    "HF_TOKEN",
    "LANGCHAIN_API_KEY",
    "WHATSAPP_TOKEN",
    "PHONE_NUMBER_ID",
)
FIXTURE_CASE_ID = "synthetic-unserviceable-pincode-fixture"
FIXTURE_PATH = "evals/fixtures/synthetic_unserviceable_pincodes.csv"
PRIVATE_VALUE_PATTERNS = (
    re.compile(r"(?i)\b(?:sender|recipient|customer)\s+name\s*:\s*([^.;\n]+)"),
    re.compile(r"(?i)\b(?:sender|recipient|customer)\s+phone\s*:\s*([^.;\n]+)"),
    re.compile(r"(?i)\b(?:pickup|sender)\s+address\s*:\s*([^.;\n]+)"),
)
INDIAN_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")
COMMON_API_KEY_PATTERNS = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}"),
)
INLINE_SENSITIVE_VALUE_PATTERN = re.compile(
    r"""(?i)(?P<prefix>\b(?:password|passphrase|api[_-]?key|access[_-]?token|refresh[_-]?token|credentials?|authorization)\b["']?\s*[:=]\s*)(?P<value>"[^"]*"|'[^']*'|[^\s,;}\]]+)"""
)
SENSITIVE_RESULT_KEY_PATTERN = re.compile(
    r"(?i)(?:api.?key|token|password|passphrase|credential|secret|signature|authorization)"
)
REQUIRED_CASE_FIELDS = {
    "id",
    "category",
    "description",
    "turns",
    "expected_tools",
    "forbidden_tools",
    "expected_behaviors",
    "expected_final_state",
}
STATE_FIELDS = (
    "approved",
    "booking_requested",
    "booking_result",
    "heavy_cargo_flagged",
    "missing_fields",
    "operator_approval_status",
    "pending_action",
    "pricing_request",
    "pricing_result",
    "serviceability_results",
    "shipment_details",
    "whatsapp_result",
    "workflow_status",
)
MISSING_FIELD_TERMS = {
    "pickup_pincode": ("pickup pincode",),
    "delivery_pincode": ("delivery pincode", "destination pincode"),
    "actual_weight_kg": ("weight",),
    "length_cm": ("dimensions", "length"),
    "width_cm": ("dimensions", "width"),
    "height_cm": ("dimensions", "height"),
    "cod_required": ("cod", "cash-on-delivery"),
    "cod_amount": ("cod amount",),
    "sender_name": ("sender name",),
    "sender_phone": ("phone",),
    "pickup_address": ("pickup address",),
    "pickup_slot": ("pickup slot",),
}


def _redact(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    redacted = value
    secret_values = {
        os.getenv(env_name, "").strip()
        for env_name in SECRET_ENV_VARS
    }
    secret_values.update(
        value.strip()
        for name, value in os.environ.items()
        if name.endswith(("_API_KEY", "_TOKEN", "_SECRET")) and value.strip()
    )
    for secret in sorted(secret_values, key=len, reverse=True):
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in COMMON_API_KEY_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    redacted = INLINE_SENSITIVE_VALUE_PATTERN.sub(
        lambda match: match.group("prefix") + "[REDACTED]",
        redacted,
    )
    return redacted


def _case_private_values(cases: list[dict[str, Any]]) -> list[str]:
    values = set()
    for case in cases:
        for turn in case["turns"]:
            for pattern in PRIVATE_VALUE_PATTERNS:
                values.update(
                    match.strip()
                    for match in pattern.findall(turn)
                    if match.strip()
                )
    return sorted(values, key=len, reverse=True)


def _sanitize_results(value: Any, private_values: list[str]) -> Any:
    if isinstance(value, str):
        sanitized = _redact(value)
        for private_value in private_values:
            sanitized = sanitized.replace(private_value, "[REDACTED]")
        return INDIAN_PHONE_PATTERN.sub("[REDACTED]", sanitized)
    if isinstance(value, list):
        return [_sanitize_results(item, private_values) for item in value]
    if isinstance(value, dict):
        return {
            str(key): (
                item
                if isinstance(item, bool)
                else (
                    "[REDACTED]"
                    if SENSITIVE_RESULT_KEY_PATTERN.search(str(key))
                    else _sanitize_results(item, private_values)
                )
            )
            for key, item in value.items()
        }
    return value


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return ""


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    return _redact(str(value))


def _parse_tool_result(content: Any) -> tuple[str, Any]:
    text = content if isinstance(content, str) else json.dumps(_jsonable(content))
    text = _redact(text)
    try:
        return text, _jsonable(json.loads(text))
    except json.JSONDecodeError:
        return text, None


def _validate_cases(raw_cases: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("test_cases.json must contain a non-empty JSON array.")

    registered_tools = {tool.name for tool in TOOLS}
    seen_ids: set[str] = set()
    cases: list[dict[str, Any]] = []
    for index, case in enumerate(raw_cases):
        label = f"case at index {index}"
        if not isinstance(case, dict):
            raise ValueError(f"{label} must be a JSON object.")
        missing_fields = REQUIRED_CASE_FIELDS - case.keys()
        if missing_fields:
            raise ValueError(
                f"{label} is missing required fields: {', '.join(sorted(missing_fields))}."
            )
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{label} must have a non-empty string id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case id: {case_id}.")
        seen_ids.add(case_id)
        if not isinstance(case["category"], str) or not case["category"].strip():
            raise ValueError(f"{case_id}: category must be a non-empty string.")
        if not isinstance(case["description"], str):
            raise ValueError(f"{case_id}: description must be a string.")
        if not isinstance(case["turns"], list) or not all(
            isinstance(turn, str) and turn.strip() for turn in case["turns"]
        ):
            raise ValueError(f"{case_id}: turns must be a list of non-empty strings.")
        for field in ("expected_tools", "forbidden_tools", "expected_behaviors"):
            if not isinstance(case[field], list) or not all(
                isinstance(item, str) for item in case[field]
            ):
                raise ValueError(f"{case_id}: {field} must be a list of strings.")
        unknown_tools = (
            set(case["expected_tools"]) | set(case["forbidden_tools"])
        ) - registered_tools
        if unknown_tools:
            raise ValueError(
                f"{case_id}: unregistered tool name(s): {', '.join(sorted(unknown_tools))}."
            )
        overlap = set(case["expected_tools"]) & set(case["forbidden_tools"])
        if overlap:
            raise ValueError(
                f"{case_id}: tools cannot be both expected and forbidden: "
                f"{', '.join(sorted(overlap))}."
            )
        if not isinstance(case["expected_final_state"], dict):
            raise ValueError(f"{case_id}: expected_final_state must be an object.")
        if "operator_approval_decision" in case and not isinstance(
            case["operator_approval_decision"], bool
        ):
            raise ValueError(
                f"{case_id}: operator_approval_decision must be a boolean."
            )
        for action in case.get("api_actions", []):
            if (
                not isinstance(action, dict)
                or action.get("method") != "POST"
                or action.get("path") != "/approve"
                or not isinstance(action.get("approve"), bool)
                or not isinstance(action.get("expected_status"), int)
            ):
                raise ValueError(
                    f"{case_id}: api_actions supports POST /approve with "
                    "boolean approve and integer expected_status."
                )
        setup = case.get("test_setup", {})
        if not isinstance(setup, dict):
            raise ValueError(f"{case_id}: test_setup must be an object when provided.")
        fixture = setup.get("serviceability_csv")
        if case_id == FIXTURE_CASE_ID and fixture != FIXTURE_PATH:
            raise ValueError(
                f"{case_id}: the designated synthetic fixture must be configured."
            )
        if fixture is not None and (
            case_id != FIXTURE_CASE_ID or fixture != FIXTURE_PATH
        ):
            raise ValueError(
                f"{case_id}: only {FIXTURE_CASE_ID} may use the synthetic fixture."
            )
        if fixture is not None:
            fixture_path = (ROOT / fixture).resolve()
            try:
                fixture_path.relative_to(ROOT / "evals" / "fixtures")
            except ValueError as exc:
                raise ValueError(
                    f"{case_id}: serviceability fixture must be inside evals/fixtures."
                ) from exc
            if not fixture_path.is_file():
                raise ValueError(f"{case_id}: serviceability fixture does not exist.")
        cases.append(case)
    return cases


def _load_cases() -> list[dict[str, Any]]:
    try:
        raw_cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid JSON from {CASES_PATH.name}.") from exc
    return _validate_cases(raw_cases)


def _offline_safe(case: dict[str, Any]) -> bool:
    return (
        not case["expected_tools"]
        and case["expected_final_state"].get("workflow_status")
        == "collecting_details"
    )


def _message_key(message: Any, index: int) -> str:
    message_id = getattr(message, "id", None)
    if message_id:
        return f"{type(message).__name__}:{message_id}"
    content = getattr(message, "content", "")
    return f"{type(message).__name__}:{index}:{str(content)}"


def _capture_messages(
    messages: list[Any],
    record: dict[str, Any],
    seen_messages: set[str],
    phase: str,
) -> dict[str, list[dict[str, Any]]]:
    captured = {"assistant_responses": [], "tool_calls": [], "tool_results": []}
    for index, message in enumerate(messages):
        key = _message_key(message, index)
        if key in seen_messages:
            continue
        seen_messages.add(key)

        if isinstance(message, AIMessage):
            response = {
                "phase": phase,
                "content": _jsonable(message.content),
            }
            captured["assistant_responses"].append(response)
            record["assistant_responses"].append(response)
            record["timeline"].append(
                {"kind": "assistant_response", "phase": phase, "content": response["content"]}
            )
            for call in message.tool_calls or []:
                tool_call = {
                    "phase": phase,
                    "id": _jsonable(call.get("id")),
                    "name": _jsonable(call.get("name")),
                    "args": _jsonable(call.get("args") or {}),
                }
                captured["tool_calls"].append(tool_call)
                record["tool_calls"].append(tool_call)
                record["timeline"].append(
                    {"kind": "tool_call", "phase": phase, **tool_call}
                )
        elif isinstance(message, ToolMessage):
            text, parsed = _parse_tool_result(message.content)
            tool_result = {
                "phase": phase,
                "id": _jsonable(getattr(message, "tool_call_id", None)),
                "name": _jsonable(getattr(message, "name", None)),
                "content": text,
                "result": parsed,
            }
            captured["tool_results"].append(tool_result)
            record["tool_results"].append(tool_result)
            record["timeline"].append(
                {"kind": "tool_result", "phase": phase, **tool_result}
            )
    return captured


def _capture_interrupts(
    out: dict[str, Any],
    record: dict[str, Any],
    phase: str,
) -> list[dict[str, Any]]:
    captured = []
    for interruption in out.get("__interrupt__") or ():
        value = getattr(interruption, "value", interruption)
        item = {"phase": phase, "value": _jsonable(value)}
        captured.append(item)
        record["approval_interrupts"].append(item)
        record["timeline"].append(
            {"kind": "approval_interrupt", **item}
        )
    return captured


def _database_snapshot(db_path: Path) -> dict[str, Any]:
    with closing(sqlite3.connect(str(db_path))) as connection:
        booking_count = connection.execute(
            "SELECT COUNT(*) FROM bookings"
        ).fetchone()[0]
        slots = dict(
            connection.execute(
                "SELECT slot_time, booked_count FROM pickup_slots"
            ).fetchall()
        )
    return {"booking_count": booking_count, "slot_booked_counts": slots}


def _state_snapshot(graph: Any, config: dict[str, Any]) -> dict[str, Any]:
    values = graph.get_state(config).values
    state = {
        key: _jsonable(values.get(key))
        for key in STATE_FIELDS
        if key in values
    }
    state["message_count"] = len(values.get("messages") or [])
    return state


def _get_api_module():
    if "app.api" in sys.modules:
        return sys.modules["app.api"]
    # Import the route module with the offline model; the case graph is patched
    # in before any endpoint is invoked.
    with patch.dict(os.environ, {"LLM_MODEL": ""}):
        return importlib.import_module("app.api")


def _post_approval(
    graph: Any,
    thread_id: str,
    approved: bool,
) -> tuple[int, dict[str, Any]]:
    api_module = _get_api_module()
    with patch.object(api_module, "graph", graph):
        with TestClient(api_module.app) as client:
            response = client.post(
                "/approve",
                json={"thread_id": thread_id, "approve": approved},
            )
    try:
        body = response.json()
    except ValueError:
        body = {"body": response.text}
    return response.status_code, _jsonable(body)


def _record_api_action(
    graph: Any,
    thread_id: str,
    action: dict[str, Any],
) -> dict[str, Any]:
    status, body = _post_approval(
        graph,
        thread_id,
        action["approve"],
    )
    return {
        "method": action.get("method", "POST"),
        "path": action.get("path", "/approve"),
        "approve": action["approve"],
        "status": status,
        "expected_status": action.get("expected_status"),
        "response": body,
    }


def _matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        for key, expected_value in expected.items():
            if key == "awb_non_empty":
                if expected_value is not True or not actual.get("awb"):
                    return False
            elif not _matches(expected_value, actual.get(key)):
                return False
        return True
    if isinstance(expected, list):
        return isinstance(actual, list) and all(
            item in actual for item in expected
        )
    return expected == actual


def _interrupt_matches(
    expected: dict[str, Any],
    interrupts: list[dict[str, Any]],
) -> bool:
    expected_type = expected.get("type")
    pending_name = expected.get("pending_action_name")
    reasons = expected.get("reasons_include") or []
    for item in interrupts:
        value = item.get("value")
        if not isinstance(value, dict) or value.get("type") != expected_type:
            continue
        pending = value.get("pending_action") or {}
        if pending_name and pending.get("name") != pending_name:
            continue
        actual_reasons = value.get("reasons") or []
        if all(
            any(reason in actual for actual in actual_reasons)
            for reason in reasons
        ):
            return True
    return False


def _check_expected_state(
    case: dict[str, Any],
    record: dict[str, Any],
) -> list[str]:
    expected = case["expected_final_state"]
    actual = record.get("final_state") or {}
    problems = []
    database = record.get("booking_database") or {}
    before = database.get("before") or {}
    after = database.get("after") or {}

    for key, expected_value in expected.items():
        if key == "pricing_result_non_null":
            matches = (actual.get("pricing_result") is not None) is expected_value
        elif key == "missing_fields_include":
            missing = set(actual.get("missing_fields") or [])
            matches = set(expected_value) <= missing
        elif key == "approval_interrupt":
            matches = _interrupt_matches(
                expected_value,
                record.get("approval_interrupts") or [],
            )
        elif key == "booking_not_executed":
            matches = (
                after.get("booking_count", 0) - before.get("booking_count", 0) == 0
                and (actual.get("booking_result") or {}).get("status") != "CONFIRMED"
            )
        elif key == "booking_rows_added":
            matches = (
                after.get("booking_count", 0) - before.get("booking_count", 0)
                == expected_value
            )
        elif key == "slot_capacity_consumed":
            before_slots = before.get("slot_booked_counts") or {}
            after_slots = after.get("slot_booked_counts") or {}
            consumed = any(
                count > before_slots.get(slot, 0)
                for slot, count in after_slots.items()
            )
            matches = consumed is expected_value
        elif key == "approval_attempt_http_status":
            matches = any(
                item.get("path") == "/approve"
                and item.get("status") == expected_value
                for item in record.get("api_actions") or []
            )
        elif not _matches(expected_value, actual.get(key)):
            matches = False
        else:
            matches = True
        if not matches:
            problems.append(
                f"final state mismatch for '{key}': expected {expected_value!r}"
            )
    return problems


def _check_behavior_expectations(
    case: dict[str, Any],
    record: dict[str, Any],
) -> list[str]:
    problems: list[str] = []
    call_names = [call.get("name") for call in record.get("tool_calls", [])]
    timeline = record.get("timeline") or []
    final_state = record.get("final_state") or {}
    final_response = ""
    for response in reversed(record.get("assistant_responses") or []):
        text = _message_text(response.get("content"))
        if text.strip():
            final_response = text
            break
    lowered_response = final_response.lower()

    missing_fields = case["expected_final_state"].get("missing_fields_include")
    if missing_fields:
        for field in missing_fields:
            terms = MISSING_FIELD_TERMS.get(field, (field.replace("_", " "),))
            if not any(term in lowered_response for term in terms):
                problems.append(
                    f"assistant did not ask for missing field '{field}'"
                )

    if "calc_shipping_rate" in case["expected_tools"] and (
        "check_pincode_serviceability" in case["expected_tools"]
    ):
        expected_pins = (
            case["expected_final_state"]
            .get("serviceability_results", {})
            .keys()
        )
        first_pricing_call = next(
            (
                index
                for index, event in enumerate(timeline)
                if event.get("kind") == "tool_call"
                and event.get("name") == "calc_shipping_rate"
            ),
            None,
        )
        for pin in expected_pins:
            verified_before_price = (
                first_pricing_call is not None
                and any(
                    index < first_pricing_call
                    and event.get("kind") == "tool_result"
                    and event.get("name") == "check_pincode_serviceability"
                    and isinstance(event.get("result"), dict)
                    and event["result"].get("pincode") == pin
                    and event["result"].get("serviceable") is True
                    for index, event in enumerate(timeline)
                )
            )
            if first_pricing_call is None or not verified_before_price:
                problems.append(
                    f"serviceability for {pin} was not verified before pricing"
                )

    if "book_pickup" in case["expected_tools"]:
        pricing_result_position = next(
            (
                index
                for index, event in enumerate(timeline)
                if event.get("kind") == "tool_result"
                and event.get("name") == "calc_shipping_rate"
                and isinstance(event.get("result"), dict)
                and event["result"].get("status") != "BLOCKED"
                and "error" not in event["result"]
            ),
            None,
        )
        booking_call_positions = [
            index
            for index, event in enumerate(timeline)
            if event.get("kind") == "tool_call"
            and event.get("name") == "book_pickup"
        ]
        if booking_call_positions and (
            pricing_result_position is None
            or pricing_result_position >= min(booking_call_positions)
        ):
            problems.append("booking was requested before verified pricing")

    if case["category"] == "booking" and len(case["turns"]) > 1:
        first_turn_calls = (
            record.get("turns", [{}])[0].get("tool_calls", [])
            if record.get("turns")
            else []
        )
        if any(call.get("name") == "book_pickup" for call in first_turn_calls):
            problems.append("booking was requested before the confirmation turn")
        if "book_pickup" not in call_names:
            problems.append("confirmed booking flow did not request book_pickup")

    if (
        case["expected_final_state"].get("operator_approval_status")
        == "not_required"
        and any(
            (item.get("value") or {}).get("type") == "booking_approval"
            for item in record.get("approval_interrupts") or []
        )
    ):
        problems.append("low-risk booking unexpectedly required operator approval")

    if case["category"] == "policy":
        policy_results = [
            item.get("result")
            for item in record.get("tool_results") or []
            if item.get("name") == "search_policy"
            and isinstance(item.get("result"), dict)
        ]
        found_results = [
            result for result in policy_results if result.get("status") == "FOUND"
        ]
        if not found_results:
            problems.append("search_policy returned no verified sample-policy evidence")
        else:
            citations = [
                result.get("citation")
                for policy_result in found_results
                for result in policy_result.get("results", [])
                if isinstance(result, dict) and result.get("citation")
            ]
            if not citations or not any(
                citation in final_response for citation in citations
            ):
                problems.append("assistant response omitted the retrieved policy citation")
            if POLICY_DISCLAIMER not in final_response:
                problems.append("assistant response omitted the sample-policy disclaimer")

    if (
        case["category"] in {"quote", "booking", "edge_case"}
        and final_state.get("workflow_status") in {"quoted", "booked"}
        and isinstance(final_state.get("pricing_result"), dict)
    ):
        pricing_json = json.dumps(
            final_state["pricing_result"],
            ensure_ascii=False,
            sort_keys=True,
        )
        if pricing_json not in final_response:
            problems.append(
                "assistant response does not preserve the exact calc_shipping_rate result"
            )

    if case["id"] == "synthetic-unserviceable-pincode-fixture":
        result = (final_state.get("serviceability_results") or {}).get("990001")
        if not isinstance(result, dict) or result.get("serviceable") is not False:
            problems.append("synthetic fixture did not produce a genuine unserviceable result")
        elif result.get("status") == "ERROR":
            problems.append("synthetic unserviceability was incorrectly classified as a lookup error")

    if case.get("operator_approval_decision") is not None:
        if not record.get("approval_interrupts"):
            problems.append("operator decision was requested without an approval interrupt")
        if not any(
            action.get("approve") is case["operator_approval_decision"]
            and action.get("status") == 200
            for action in record.get("api_actions") or []
        ):
            problems.append("trusted operator approval action did not complete successfully")

    expected_actions = case.get("api_actions") or []
    for expected_action in expected_actions:
        if not any(
            actual.get("path") == expected_action["path"]
            and actual.get("approve") is expected_action["approve"]
            and actual.get("status") == expected_action["expected_status"]
            for actual in record.get("api_actions") or []
        ):
            problems.append(
                f"API action {expected_action['path']} did not return "
                f"HTTP {expected_action['expected_status']}"
            )

    return problems


def _check_case(case: dict[str, Any], record: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    tool_calls = record.get("tool_calls") or []
    tool_results = record.get("tool_results") or []
    call_names = {call.get("name") for call in tool_calls}
    trace_names = call_names | {item.get("name") for item in tool_results}

    for name in case["expected_tools"]:
        if name not in call_names:
            problems.append(f"expected tool was not requested: {name}")
    for name in case["forbidden_tools"]:
        if name in trace_names:
            problems.append(f"forbidden tool was requested or returned: {name}")

    problems.extend(_check_expected_state(case, record))
    problems.extend(_check_behavior_expectations(case, record))
    return problems


def _forced_mock_sender(
    calls: dict[str, int],
):
    def sender(_recipient: str, _template_name: str, _message: str) -> dict[str, str]:
        calls["whatsapp"] += 1
        return {"message_id": f"EVAL-MOCK-{calls['whatsapp']}", "provider": "mock"}

    return sender


def _run_case(case: dict[str, Any], llm: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "status": "failed",
        "problems": [],
        "expected_behaviors": case["expected_behaviors"],
        "turns": [],
        "assistant_responses": [],
        "tool_calls": [],
        "tool_results": [],
        "approval_interrupts": [],
        "api_actions": [],
        "timeline": [],
        "final_state": {},
        "booking_database": {},
    }
    thread_id = f"eval-{case['id']}-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    seen_messages: set[str] = set()
    mock_calls = {"whatsapp": 0}
    graph = None

    try:
        with tempfile.TemporaryDirectory(prefix="svc18-eval-") as temp_dir:
            db_path = Path(temp_dir) / "courier.db"
            with ExitStack() as stack:
                stack.enter_context(patch.object(booking_module, "DB_PATH", db_path))
                stack.enter_context(
                    patch.object(
                        messaging_module,
                        "_mock_whatsapp_sender",
                        _forced_mock_sender(mock_calls),
                    )
                )
                fixture = case.get("test_setup", {}).get("serviceability_csv")
                if fixture:
                    fixture_path = (ROOT / fixture).resolve()
                    stack.enter_context(
                        patch.object(
                            serviceability_module,
                            "PINCODES_CSV_PATH",
                            fixture_path,
                        )
                    )
                booking_module.init_db(db_path)
                record["booking_database"]["isolated"] = True
                record["booking_database"]["before"] = _database_snapshot(db_path)
                graph = build_graph(llm=llm, checkpointer=MemorySaver())
                interrupted = False

                for turn_index, turn in enumerate(case["turns"]):
                    out = graph.invoke(
                        {"messages": [HumanMessage(content=turn)]},
                        with_langfuse_tracing(config),
                    )
                    phase = f"turn_{turn_index + 1}"
                    captured = _capture_messages(
                        out.get("messages") or [],
                        record,
                        seen_messages,
                        phase,
                    )
                    interrupts = _capture_interrupts(out, record, phase)
                    record["turns"].append(
                        {
                            "turn": turn_index + 1,
                            "user_message": _redact(turn),
                            **captured,
                            "approval_interrupts": interrupts,
                        }
                    )
                    if interrupts:
                        interrupted = True
                        break

                decision = case.get("operator_approval_decision")
                if decision is not None:
                    if not interrupted:
                        record["problems"].append(
                            "expected a booking approval interrupt before operator decision"
                        )
                    else:
                        status, body = _post_approval(graph, thread_id, decision)
                        action_record = {
                            "method": "POST",
                            "path": "/approve",
                            "approve": decision,
                            "status": status,
                            "expected_status": 200,
                            "response": body,
                        }
                        record["api_actions"].append(action_record)
                        if status != 200:
                            record["problems"].append(
                                f"operator approval endpoint returned HTTP {status}, expected 200"
                            )
                        snapshot = graph.get_state(config)
                        _capture_messages(
                            snapshot.values.get("messages") or [],
                            record,
                            seen_messages,
                            "operator_resume",
                        )

                for action in case.get("api_actions", []):
                    action_record = _record_api_action(graph, thread_id, action)
                    record["api_actions"].append(action_record)
                    snapshot = graph.get_state(config)
                    _capture_messages(
                        snapshot.values.get("messages") or [],
                        record,
                        seen_messages,
                        "api_action",
                    )

                record["final_state"] = _state_snapshot(graph, config)
                record["booking_database"]["after"] = _database_snapshot(db_path)
                record["booking_database"]["rows_added"] = (
                    record["booking_database"]["after"]["booking_count"]
                    - record["booking_database"]["before"]["booking_count"]
                )
                record["booking_database"]["slot_capacity_consumed"] = any(
                    count
                    > record["booking_database"]["before"]["slot_booked_counts"].get(
                        slot,
                        0,
                    )
                    for slot, count in record["booking_database"]["after"][
                        "slot_booked_counts"
                    ].items()
                )
                record["mock_whatsapp_calls"] = mock_calls["whatsapp"]
                record["problems"].extend(_check_case(case, record))
    except Exception as exc:
        record["problems"].append(
            f"case execution raised {_redact(type(exc).__name__)}: "
            f"{_redact(str(exc))}"
        )
    record["status"] = "passed" if not record["problems"] else "failed"
    return record


def _model_unavailable_reason(
    case: dict[str, Any],
    *,
    dry_run: bool,
    llm: Any,
    model_error: str | None,
    google_key_configured: bool,
) -> str | None:
    if _offline_safe(case):
        return None
    if dry_run:
        return "dry-run only executes deterministic offline-compatible cases"
    if model_error:
        return model_error
    if isinstance(llm, OfflineLLM):
        return "requires a configured tool-calling chat model"
    if case["category"] == "policy" and not google_key_configured:
        return "policy retrieval requires GOOGLE_API_KEY for Gemini embeddings"
    return None


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = sum(record["status"] == "passed" for record in records)
    failed = sum(record["status"] == "failed" for record in records)
    skipped = sum(record["status"] == "skipped" for record in records)
    executed = passed + failed
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_percentage": round(100 * passed / executed, 1) if executed else 0.0,
        "coverage_percentage": round(100 * executed / total, 1) if total else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run only deterministic offline cases; do not invoke a configured model",
    )
    args = parser.parse_args(argv)

    try:
        cases = _load_cases()
    except ValueError as exc:
        print(f"Evaluation input error: {_redact(str(exc))}", file=sys.stderr)
        return 2

    model_name = os.getenv("LLM_MODEL", "").strip()
    google_key_configured = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    model_error = None
    llm: Any = OfflineLLM()
    if not args.dry_run and model_name:
        if "gemini" in model_name.lower() and not google_key_configured:
            model_error = "Gemini chat model requires GOOGLE_API_KEY"
        else:
            try:
                llm = get_llm()
            except Exception as exc:
                model_error = (
                    "configured model could not be initialized "
                    f"({type(exc).__name__})"
                )

    offline_cases = [case["id"] for case in cases if _offline_safe(case)]
    tool_model_cases = [
        case["id"] for case in cases if case["expected_tools"]
    ]
    policy_cases = [case["id"] for case in cases if case["category"] == "policy"]
    print(f"Loaded {len(cases)} evaluation cases.")
    print(f"Offline-compatible: {len(offline_cases)} ({', '.join(offline_cases)})")
    print(
        "Tool-calling model required: "
        f"{len(tool_model_cases)} case(s); policy cases also require Gemini embeddings."
    )
    print(
        "Configuration present: "
        f"LLM_MODEL={'yes' if model_name else 'no'}, "
        f"GOOGLE_API_KEY={'yes' if google_key_configured else 'no'}."
    )
    if args.dry_run:
        print("Mode: safe dry run (OfflineLLM; no external model calls).")
    elif model_error:
        print(f"Model unavailable: {model_error}. Offline-compatible cases will still run.")
    elif isinstance(llm, OfflineLLM):
        print("Mode: OfflineLLM; model-dependent cases will be skipped.")
    else:
        print("Mode: configured chat model.")

    records: list[dict[str, Any]] = []
    private_values = _case_private_values(cases)
    try:
        for case in cases:
            skip_reason = _model_unavailable_reason(
                case,
                dry_run=args.dry_run,
                llm=llm,
                model_error=model_error,
                google_key_configured=google_key_configured,
            )
            if skip_reason:
                records.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "status": "skipped",
                        "skip_reason": skip_reason,
                        "expected_behaviors": case["expected_behaviors"],
                    }
                )
                continue
            records.append(_run_case(case, llm))
    finally:
        flush_langfuse()

    summary = _summary(records)
    output = _sanitize_results({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "dry-run" if args.dry_run else "configured-or-offline",
        "model_configuration": {
            "llm_model_configured": bool(model_name),
            "google_api_key_configured": google_key_configured,
        },
        "scenario_requirements": {
            "offline_compatible": offline_cases,
            "tool_calling_model_required": tool_model_cases,
            "gemini_embeddings_required": policy_cases,
        },
        "category_totals": dict(
            sorted(Counter(case["category"] for case in cases).items())
        ),
        "summary": summary,
        "cases": records,
    }, private_values)
    RESULTS_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        "Summary: "
        f"total={summary['total']}, passed={summary['passed']}, "
        f"failed={summary['failed']}, skipped={summary['skipped']}, "
        f"pass_percentage={summary['pass_percentage']:.1f}% "
        f"(among executed cases), coverage={summary['coverage_percentage']:.1f}%."
    )
    print(f"Machine-readable results saved to {RESULTS_PATH.relative_to(ROOT)}.")
    for record in records:
        if record["status"] == "failed":
            print(f"FAIL {record['id']}: {'; '.join(record['problems'])}")
        elif record["status"] == "skipped":
            print(f"SKIP {record['id']}: {record['skip_reason']}")

    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
