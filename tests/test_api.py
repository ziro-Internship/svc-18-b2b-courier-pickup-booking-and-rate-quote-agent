import sqlite3

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import app.api as api_module
import app.tools.booking as booking_module
from app.graph import build_graph
from app.llm import OfflineLLM
from app.tools.booking import init_db

client = TestClient(api_module.app)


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
    monkeypatch.setattr(api_module, "graph", build_graph(llm=EchoLLM()))

    response = client.post(
        "/webhook",
        json={"sender_id": "webhook-success", "message": "Hello"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "received: Hello; previous: ",
        "pending_action": None,
    }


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
    response = client.post("/webhook", json=payload)

    assert response.status_code == 422


def test_webhook_uses_separate_sender_threads(monkeypatch):
    monkeypatch.setattr(api_module, "graph", build_graph(llm=EchoLLM()))

    client.post(
        "/webhook",
        json={"sender_id": "webhook-sender-a", "message": "Pickup pincode: 900008"},
    )
    client.post(
        "/webhook",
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
        json={"sender_id": sender_id, "message": "Pickup pincode: 900008"},
    )
    response = client.post(
        "/webhook",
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
        json={"sender_id": sender_id, "message": "send Ravi: your order is ready"},
    )
    assert initial.status_code == 200
    assert initial.json()["pending_action"]["name"] == "send_message"

    follow_up = client.post(
        "/webhook",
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
        json={"sender_id": "webhook-error", "message": "Hello"},
    )

    assert response.status_code == 500
    assert "internal-secret" not in response.text


def test_chat_and_approve(monkeypatch):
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


def test_booking_approval_rejection_is_persisted_and_cannot_be_reapproved(
    tmp_path,
    monkeypatch,
):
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

    stale_approval = client.post(
        "/approve",
        json={"thread_id": thread_id, "approve": True},
    )
    assert stale_approval.status_code == 409
    with sqlite3.connect(str(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
