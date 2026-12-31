import sqlite3

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import app.api as api_module
import app.tools.booking as booking_module
from app.graph import build_graph
from app.llm import OfflineLLM
from app.tools.booking import init_db

client = TestClient(api_module.app)
TEST_WEBHOOK_SECRET = "test-webhook-secret-value"
WEBHOOK_HEADERS = {"X-Webhook-Secret": TEST_WEBHOOK_SECRET}


@pytest.fixture(autouse=True)
def _set_webhook_secret(monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", TEST_WEBHOOK_SECRET)


def _mock_langfuse_api_helper(monkeypatch):
    invocations = []
    session_ids = {}

    class TraceProbe(BaseCallbackHandler):
        def __init__(self):
            self.starts = 0

        def on_chain_start(self, *args, **kwargs):
            self.starts += 1

    def attach(config):
        traced_config = dict(config)
        thread_id = traced_config["configurable"]["thread_id"]
        session_id = session_ids.setdefault(
            thread_id,
            f"pseudonymous-session-{len(session_ids) + 1}",
        )
        traced_config["metadata"] = {
            **traced_config.get("metadata", {}),
            "langfuse_session_id": session_id,
        }
        handler = TraceProbe()
        traced_config["callbacks"] = [handler]
        invocations.append((traced_config, handler))
        return traced_config

    monkeypatch.setattr(api_module, "with_langfuse_tracing", attach)
    return invocations


class EchoLLM:
    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        human_messages = [
            message.content
            for message in messages
            if isinstance(message, HumanMessage)
        ]
        previous = " | ".join(human_messages[:-1])
        return AIMessage(content=f"received: {human_messages[-1]}; previous: {previous}")


def test_health():
    assert client.get("/health").json() == {"ok": True}


def test_webhook_returns_graph_response(monkeypatch):
    trace_invocations = _mock_langfuse_api_helper(monkeypatch)
    monkeypatch.setattr(api_module, "graph", build_graph(llm=EchoLLM()))

    response = client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": "webhook-success", "message": "Hello"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "received: Hello; previous: ",
        "pending_action": None,
    }
    assert len(trace_invocations) == 1
    config, handler = trace_invocations[0]
    assert config["configurable"]["thread_id"] == "webhook-success"
    assert config["metadata"]["langfuse_session_id"] != "webhook-success"
    assert handler.starts > 0


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "Hello"},
        {"sender_id": "webhook-invalid"},
        {"sender_id": " ", "message": "Hello"},
        {"sender_id": "webhook-invalid", "message": "  "},
    ],
)
def test_webhook_rejects_missing_or_blank_fields(payload):
    response = client.post("/webhook", headers=WEBHOOK_HEADERS, json=payload)

    assert response.status_code == 422


def test_webhook_rejects_missing_invalid_and_unconfigured_secret(monkeypatch):
    called = False

    class GuardedGraph:
        async def aget_state(self, _config):
            nonlocal called
            called = True
            return type("Snapshot", (), {"tasks": [], "values": {}})()

        async def ainvoke(self, *_args, **_kwargs):
            nonlocal called
            called = True
            raise AssertionError("graph must not run without valid webhook secret")

    monkeypatch.setattr(api_module, "graph", GuardedGraph())
    payload = {"sender_id": "webhook-auth", "message": "Hello"}

    missing = client.post("/webhook", json=payload)
    assert missing.status_code == 401
    assert TEST_WEBHOOK_SECRET not in missing.text

    invalid = client.post(
        "/webhook",
        headers={"X-Webhook-Secret": "wrong-secret"},
        json=payload,
    )
    assert invalid.status_code == 401
    assert TEST_WEBHOOK_SECRET not in invalid.text
    assert "wrong-secret" not in invalid.text

    monkeypatch.delenv("WEBHOOK_SECRET", raising=False)
    unconfigured = client.post("/webhook", headers=WEBHOOK_HEADERS, json=payload)
    assert unconfigured.status_code == 401
    assert TEST_WEBHOOK_SECRET not in unconfigured.text

    monkeypatch.setenv("WEBHOOK_SECRET", "   ")
    blank = client.post("/webhook", headers=WEBHOOK_HEADERS, json=payload)
    assert blank.status_code == 401
    assert called is False


def test_webhook_uses_separate_sender_threads(monkeypatch):
    monkeypatch.setattr(api_module, "graph", build_graph(llm=EchoLLM()))

    client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": "webhook-sender-a", "message": "Pickup pincode: 900008"},
    )
    client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": "webhook-sender-b", "message": "Delivery pincode: 900007"},
    )

    first_messages = api_module.graph.get_state(
        {"configurable": {"thread_id": "webhook-sender-a"}}
    ).values["messages"]
    second_messages = api_module.graph.get_state(
        {"configurable": {"thread_id": "webhook-sender-b"}}
    ).values["messages"]
    assert [
        message.content
        for message in first_messages
        if isinstance(message, HumanMessage)
    ] == ["Pickup pincode: 900008"]
    assert [
        message.content
        for message in second_messages
        if isinstance(message, HumanMessage)
    ] == ["Delivery pincode: 900007"]


def test_webhook_preserves_follow_up_conversation_memory(monkeypatch):
    monkeypatch.setattr(api_module, "graph", build_graph(llm=EchoLLM()))
    sender_id = "webhook-memory"

    client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": sender_id, "message": "Pickup pincode: 900008"},
    )
    response = client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": sender_id, "message": "Weight: 2 kg"},
    )

    assert response.status_code == 200
    assert "previous: Pickup pincode: 900008" in response.json()["reply"]
    messages = api_module.graph.get_state(
        {"configurable": {"thread_id": sender_id}}
    ).values["messages"]
    assert [message.content for message in messages if isinstance(message, HumanMessage)] == [
        "Pickup pincode: 900008",
        "Weight: 2 kg",
    ]


def test_webhook_does_not_continue_while_approval_is_pending(monkeypatch):
    monkeypatch.setattr(api_module, "graph", build_graph(llm=OfflineLLM()))
    sender_id = "webhook-approval"

    initial = client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": sender_id, "message": "send Ravi: your order is ready"},
    )
    assert initial.status_code == 200
    assert initial.json()["pending_action"]["name"] == "send_message"

    follow_up = client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": sender_id, "message": "Actually, send a different message."},
    )

    assert follow_up.status_code == 409


@pytest.mark.parametrize("failure_point", ["state", "invoke"])
def test_webhook_hides_graph_exception_details(monkeypatch, failure_point):
    class FailingGraph:
        async def aget_state(self, _config):
            if failure_point == "state":
                raise RuntimeError("internal-secret")
            return type("Snapshot", (), {"tasks": [], "values": {}})()

        async def ainvoke(self, *_args, **_kwargs):
            if failure_point == "invoke":
                raise RuntimeError("internal-secret")
            raise AssertionError("ainvoke should not run")

    monkeypatch.setattr(api_module, "graph", FailingGraph())

    response = client.post(
        "/webhook",
        headers=WEBHOOK_HEADERS,
        json={"sender_id": "webhook-error", "message": "Hello"},
    )

    assert response.status_code == 500
    assert "internal-secret" not in response.text


def test_chat_and_approve(monkeypatch):
    trace_invocations = _mock_langfuse_api_helper(monkeypatch)

    class ScriptedLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            if any(isinstance(message, ToolMessage) for message in messages):
                assert any(
                    isinstance(message, HumanMessage)
                    and message.content == "send Asha: meeting at 5"
                    for message in messages
                )
                return AIMessage(content="(demo) message to Asha: meeting at 5")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_message",
                        "args": {"to": "Asha", "text": "meeting at 5"},
                        "id": "api-send-message",
                    }
                ],
            )

    monkeypatch.setattr(api_module, "graph", build_graph(llm=ScriptedLLM()))
    r = client.post("/chat", json={"thread_id": "api1", "message": "send Asha: meeting at 5"}).json()
    assert r["pending_action"]["name"] == "send_message"
    r = client.post("/approve", json={"thread_id": "api1", "approve": True}).json()
    assert "(demo) message to Asha" in r["reply"]
    assert len(trace_invocations) == 2
    configs = [config for config, _ in trace_invocations]
    assert all(config["configurable"]["thread_id"] == "api1" for config in configs)
    assert configs[0]["metadata"]["langfuse_session_id"] == configs[1]["metadata"][
        "langfuse_session_id"
    ]
    assert all(len(config["callbacks"]) == 1 for config in configs)
    assert all(handler.starts > 0 for _, handler in trace_invocations)


def test_booking_approval_rejection_is_persisted_and_cannot_be_reapproved(
    tmp_path,
    monkeypatch,
):
    trace_invocations = _mock_langfuse_api_helper(monkeypatch)
    db_path = tmp_path / "api-rejected-booking.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)

    class BookingLLM:
        def __init__(self):
            self.responses = [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "check_pincode_serviceability",
                            "args": {"pincode": "900008"},
                            "id": "api-pickup-check",
                        },
                        {
                            "name": "check_pincode_serviceability",
                            "args": {"pincode": "900008"},
                            "id": "api-delivery-check",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calc_shipping_rate",
                            "args": {
                                "weight_kg": 2.0,
                                "length_cm": 20.0,
                                "width_cm": 15.0,
                                "height_cm": 10.0,
                                "zone": "B",
                                "is_oda": False,
                                "cod_amount": 60000.0,
                            },
                            "id": "api-rate",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "book_pickup",
                            "args": {
                                "sender_name": "Asha",
                                "sender_phone": "9876543210",
                                "pickup_address": "12 Industrial Estate",
                                "pickup_pincode": "900008",
                                "slot_time": "10:00-13:00",
                                "chargeable_weight": 2.0,
                                "cod_amount": 60000.0,
                            },
                            "id": "api-booking",
                        }
                    ],
                ),
                AIMessage(content="This should not be used as approval."),
            ]

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return self.responses.pop(0)

    monkeypatch.setattr(api_module, "graph", build_graph(llm=BookingLLM()))
    thread_id = "api-rejected-high-cod"
    response = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": (
                "Please quote and book a courier pickup.\n"
                "Pickup pincode: 900008\n"
                "Delivery pincode: 900008\n"
                "Weight: 2 kg\n"
                "Dimensions: 20 x 15 x 10 cm\n"
                "COD amount: INR 60000\n"
                "Sender name: Asha\n"
                "Sender phone: 9876543210\n"
                "Pickup address: 12 Industrial Estate\n"
                "Pickup slot: 10:00-13:00"
            ),
        },
    )
    assert response.status_code == 200
    assert response.json()["approval_request"]["type"] == "booking_approval"

    blocked_chat = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Go ahead and book it."},
    )
    assert blocked_chat.status_code == 409

    rejected = client.post(
        "/approve",
        json={"thread_id": thread_id, "approve": False},
    )
    assert rejected.status_code == 200
    assert "not booked" in rejected.json()["reply"].lower()
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
        assert connection.execute(
            "SELECT booked_count FROM pickup_slots WHERE slot_time = ?",
            ("10:00-13:00",),
        ).fetchone()[0] == 0
    assert len(trace_invocations) == 2
    configs = [config for config, _ in trace_invocations]
    assert all(
        config["configurable"]["thread_id"] == thread_id
        for config in configs
    )
    assert configs[0]["metadata"]["langfuse_session_id"] == configs[1]["metadata"][
        "langfuse_session_id"
    ]
    assert all(len(config["callbacks"]) == 1 for config in configs)

    stale_approval = client.post(
        "/approve",
        json={"thread_id": thread_id, "approve": True},
    )
    assert stale_approval.status_code == 409
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
def test_high_cod_misleading_llm_response_does_not_claim_approval_or_booking(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "api-misleading-high-cod.db"
    init_db(db_path)
    monkeypatch.setattr(booking_module, "DB_PATH", db_path)
    class MisleadingLLM:
        def bind_tools(self, _tools):
            return self
        def invoke(self, _messages):
            return AIMessage(
                content="Operator approval has been recorded. Proceeding with your booking now."
            )
    monkeypatch.setattr(
        api_module,
        "graph",
        build_graph(llm=MisleadingLLM()),
    )
    response = client.post(
        "/chat",
        json={
            "thread_id": "api-misleading-high-cod",
            "message": (
                "Please book a courier pickup.\n"
                "Pickup pincode: 900008\n"
                "Delivery pincode: 900008\n"
                "Weight: 2 kg\n"
                "Dimensions: 20 x 15 x 10 cm\n"
                "COD amount: INR 60000\n"
                "Sender name: Asha\n"
                "Sender phone: 9876543210\n"
                "Pickup address: 12 Industrial Estate\n"
                "Pickup slot: 10:00-13:00"
            ),
        },
    )
    assert response.status_code == 200
    data = response.json()
    reply = data.get("reply", "")
    if isinstance(reply, list):
        reply = " ".join(
            item.get("text", "") for item in reply if isinstance(item, dict)
        )
    reply = reply.lower()
    assert "no booking has been created" in reply
    assert "approval has been recorded" not in reply
    assert "proceeding with your booking" not in reply
    assert data.get("approval_request") is None
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM bookings"
        ).fetchone()[0] == 0
