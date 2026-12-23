import app.api as api_module
from app.graph import build_graph
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from fastapi.testclient import TestClient

client = TestClient(api_module.app)


def test_health():
    assert client.get("/health").json() == {"ok": True}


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
