"""HTTP API for your agent (Day 12). Run: uvicorn app.api:app --reload"""
import hmac
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from app.graph import build_graph
from app.tracing import with_langfuse_tracing

load_dotenv()
app = FastAPI(title="Agent API")
graph = build_graph()


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class WebhookIn(BaseModel):
    sender_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("sender_id")
    @classmethod
    def sender_id_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("sender_id must not be blank")
        return value

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ApproveIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approve: bool


@app.get("/health")
def health():
    return {"ok": True}


def _interrupt_requests(snapshot) -> list[dict]:
    requests = []
    for task in snapshot.tasks:
        for interruption in task.interrupts:
            if isinstance(interruption.value, dict):
                requests.append(interruption.value)
    return requests


def _graph_response(out: dict) -> dict:
    interruptions = out.get("__interrupt__") or ()
    if interruptions:
        request = interruptions[0].value
        return {
            "reply": request.get("message", "Operator approval is required."),
            "pending_action": request.get("pending_action"),
            "approval_request": request,
        }
    return {
        "reply": out["messages"][-1].content,
        "pending_action": out.get("pending_action"),
    }


def _approval_is_pending(snapshot) -> bool:
    if _interrupt_requests(snapshot):
        return True
    values = snapshot.values
    return (
        isinstance(values.get("pending_action"), dict)
        and values.get("operator_approval_status") == "pending"
    )


@app.post("/chat")
def chat(body: ChatIn):
    config = {"configurable": {"thread_id": body.thread_id}}
    if _interrupt_requests(graph.get_state(config)):
        raise HTTPException(
            status_code=409,
            detail="This thread is waiting for operator approval. Use /approve first.",
        )
    out = graph.invoke(
        {"messages": [HumanMessage(content=body.message)]},
        with_langfuse_tracing(config),
    )
    return _graph_response(out)


def _verify_webhook_secret(provided_secret: str | None) -> None:
    expected_secret = os.getenv("WEBHOOK_SECRET", "").strip()
    if not expected_secret or not provided_secret:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not hmac.compare_digest(provided_secret, expected_secret):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.post("/webhook")
async def webhook(
    body: WebhookIn,
    x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
):
    _verify_webhook_secret(x_webhook_secret)
    config = {"configurable": {"thread_id": body.sender_id}}
    try:
        snapshot = await graph.aget_state(config)
        if _approval_is_pending(snapshot):
            raise HTTPException(
                status_code=409,
                detail="This sender thread is waiting for operator approval. Use /approve first.",
            )
        out = await graph.ainvoke(
            {"messages": [HumanMessage(content=body.message)]},
            with_langfuse_tracing(config),
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="The message could not be processed. Please try again later.",
        ) from None
    return _graph_response(out)


@app.post("/approve")
def approve(body: ApproveIn):
    config = {"configurable": {"thread_id": body.thread_id}}
    snapshot = graph.get_state(config)
    interruptions = _interrupt_requests(snapshot)
    if interruptions:
        request = interruptions[0]
        if request.get("type") == "booking_approval":
            out = graph.invoke(
                Command(resume={"approved": body.approve}),
                with_langfuse_tracing(config),
            )
            return _graph_response(out)

    values = snapshot.values
    pending_action = values.get("pending_action")
    if (
        not isinstance(pending_action, dict)
        or values.get("operator_approval_status") != "pending"
    ):
        raise HTTPException(
            status_code=409,
            detail="There is no pending approval for this thread.",
        )
    if not body.approve:
        graph.update_state(
            config,
            {
                "pending_action": None,
                "approved": False,
                "operator_approval_status": "rejected",
                "workflow_status": "rejected",
            },
        )
        return {"reply": "Okay, I won't do that.", "pending_action": None}
    # Run the waiting tool call, then let the agent answer.
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, with_langfuse_tracing(config))
    return _graph_response(out)
