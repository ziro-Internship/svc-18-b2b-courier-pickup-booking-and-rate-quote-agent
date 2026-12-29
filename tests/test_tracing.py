import json
from types import SimpleNamespace

import pytest

import app.tracing as tracing


@pytest.fixture(autouse=True)
def reset_tracing_state(monkeypatch):
    monkeypatch.setattr(tracing, "_CLIENT", None)
    monkeypatch.setattr(tracing, "load_dotenv", lambda: False)
    for name in (
        "LANGFUSE_TRACING_ENABLED",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_SESSION_HMAC_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _enable_tracing(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-test-key")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.test")
    monkeypatch.setenv("LANGFUSE_SESSION_HMAC_KEY", "dedicated-hmac-test-key")


class FakeClient:
    def __init__(self):
        self._resources = SimpleNamespace(mask=None)
        self.flush_calls = 0
        self.flush_error = None

    def flush(self):
        self.flush_calls += 1
        if self.flush_error is not None:
            raise self.flush_error


class FakeHandler:
    instances = []
    raise_error = True

    def __init__(self):
        self.raise_error = True
        self.instances.append(self)
        self.callback_metadata = None

    def on_chain_start(self, _serialized, _inputs, **kwargs):
        self.callback_metadata = kwargs.get("metadata")


def _install_fake_sdk(monkeypatch, *, handler_error=None, client_error=None):
    calls = []
    client = FakeClient()

    class FakeLangfuse:
        def __init__(self, **kwargs):
            calls.append("client")
            if client_error is not None:
                raise client_error
            client._resources.mask = kwargs["mask"]

    def get_client():
        calls.append("get_client")
        return client

    class Handler(FakeHandler):
        def __init__(self):
            calls.append("handler")
            if handler_error is not None:
                raise handler_error
            super().__init__()

    monkeypatch.setattr(
        tracing,
        "_load_langfuse_components",
        lambda: (FakeLangfuse, get_client, Handler),
    )
    FakeHandler.instances.clear()
    return client, calls, Handler


def test_tracing_disabled_returns_config_without_loading_sdk(monkeypatch):
    monkeypatch.setattr(
        tracing,
        "_load_langfuse_components",
        lambda: pytest.fail("SDK should not load when tracing is disabled"),
    )
    original = {"configurable": {"thread_id": "thread-1"}}

    result = tracing.with_langfuse_tracing(original)

    assert result == original
    assert result is not original


def test_missing_configuration_disables_tracing_without_loading_sdk(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test-key")
    monkeypatch.setattr(
        tracing,
        "_load_langfuse_components",
        lambda: pytest.fail("SDK should not load with incomplete configuration"),
    )
    original = {"configurable": {"thread_id": "thread-2"}}

    result = tracing.with_langfuse_tracing(original)

    assert result == original
    assert "callbacks" not in result


def test_enabled_tracing_preserves_config_and_initializes_mask_before_handler(
    monkeypatch,
):
    _enable_tracing(monkeypatch)
    client, calls, handler_type = _install_fake_sdk(monkeypatch)
    existing_callback = object()
    original = {
        "configurable": {"thread_id": "conversation-thread"},
        "callbacks": [existing_callback],
        "metadata": {"source": "synthetic-eval"},
        "tags": ["test"],
        "run_name": "agent-run",
    }

    result = tracing.with_langfuse_tracing(original)

    assert calls == ["client", "get_client", "handler"]
    assert client._resources.mask is tracing.mask_sensitive_data
    assert result["configurable"] == original["configurable"]
    assert result["metadata"]["source"] == "synthetic-eval"
    assert result["tags"] == ["test"]
    assert result["run_name"] == "agent-run"
    assert result["metadata"]["langfuse_trace_name"] == "svc18.graph.invoke"
    assert original["metadata"] == {"source": "synthetic-eval"}
    assert original["callbacks"] == [existing_callback]
    handlers = [item for item in result["callbacks"] if isinstance(item, handler_type)]
    assert len(handlers) == 1
    assert handlers[0].raise_error is False
    assert len(FakeHandler.instances) == 1


def test_session_id_is_stable_and_does_not_expose_thread_id(monkeypatch):
    _enable_tracing(monkeypatch)
    _install_fake_sdk(monkeypatch)
    config = {"configurable": {"thread_id": "phone-number-like-thread-id"}}

    first = tracing.with_langfuse_tracing(config)
    second = tracing.with_langfuse_tracing(config)

    first_session = first["metadata"]["langfuse_session_id"]
    assert first_session == second["metadata"]["langfuse_session_id"]
    assert first_session != config["configurable"]["thread_id"]
    assert "phone-number-like-thread-id" not in first_session
    assert len(first["callbacks"]) == 1
    assert len(second["callbacks"]) == 1
    assert first["callbacks"][0] is not second["callbacks"][0]


def test_callback_metadata_pseudonymizes_thread_and_trace_identifiers(
    monkeypatch,
):
    _enable_tracing(monkeypatch)
    _install_fake_sdk(monkeypatch)
    thread_id = "svc18-synthetic-smoke-raw-thread-id"
    original = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "thread_id": thread_id,
            "session_id": thread_id,
            "langfuse_user_id": thread_id,
            "note": f"conversation thread {thread_id}",
        },
    }

    result = tracing.with_langfuse_tracing(original)
    session_id = result["metadata"]["langfuse_session_id"]
    callback = result["callbacks"][0]
    callback_metadata = {
        **result["metadata"],
        "thread_id": thread_id,
        "session_id": thread_id,
    }
    callback.on_chain_start(
        {},
        {},
        run_id="synthetic-run",
        metadata=callback_metadata,
    )
    exported_metadata = callback.callback_metadata
    serialized_metadata = json.dumps(exported_metadata)

    assert result["configurable"]["thread_id"] == thread_id
    assert original["metadata"]["thread_id"] == thread_id
    assert result["metadata"]["thread_id"] == session_id
    assert result["metadata"]["session_id"] == session_id
    assert result["metadata"]["langfuse_user_id"] == session_id
    assert exported_metadata["thread_id"] == session_id
    assert exported_metadata["session_id"] == session_id
    assert exported_metadata["langfuse_user_id"] == session_id
    assert session_id in exported_metadata["note"]
    assert thread_id not in serialized_metadata
    assert thread_id not in json.dumps(result["metadata"])

    from langfuse.langchain import CallbackHandler as SDKCallbackHandler

    trace_attributes = SDKCallbackHandler._parse_langfuse_trace_attributes(
        callback,
        metadata=exported_metadata,
        tags=None,
    )
    assert trace_attributes["session_id"] == session_id
    assert trace_attributes["metadata"]["thread_id"] == session_id
    assert thread_id not in json.dumps(trace_attributes)
    assert (
        SDKCallbackHandler._get_langgraph_resume_key(
            callback,
            exported_metadata,
        )
        == session_id
    )


def test_handler_creation_failure_falls_back_without_tracing(monkeypatch, caplog):
    _enable_tracing(monkeypatch)
    _install_fake_sdk(
        monkeypatch,
        handler_error=RuntimeError("must-not-be-logged"),
    )
    original = {"configurable": {"thread_id": "thread-3"}}

    result = tracing.with_langfuse_tracing(original)

    assert result == original
    assert "callbacks" not in result
    assert "must-not-be-logged" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_mask_initialization_failure_disables_tracing(monkeypatch):
    _enable_tracing(monkeypatch)
    _install_fake_sdk(monkeypatch, client_error=RuntimeError("private"))
    original = {"configurable": {"thread_id": "thread-4"}}

    result = tracing.with_langfuse_tracing(original)

    assert result == original
    assert "callbacks" not in result


def test_flush_failure_is_non_fatal_and_does_not_log_exception_text(
    monkeypatch,
    caplog,
):
    _enable_tracing(monkeypatch)
    client, _, _ = _install_fake_sdk(monkeypatch)
    tracing.with_langfuse_tracing({"configurable": {"thread_id": "thread-5"}})
    client.flush_error = RuntimeError("private-flush-detail")

    assert tracing.flush_langfuse() is False
    assert client.flush_calls == 1
    assert "private-flush-detail" not in caplog.text
    assert "RuntimeError" in caplog.text


def test_mask_redacts_messages_contacts_identifiers_and_secrets():
    payload = {
        "input": {
            "messages": [
                {"role": "user", "content": "Sender phone: 9876543210 at 12 Main Road"}
            ]
        },
        "tool_args": {
            "sender_name": "Synthetic Sender",
            "sender_phone": "9876543210",
            "pickup_address": "12 Main Road",
            "delivery_pincode": 900011,
            "awb": "AWB-SYNTHETIC-123",
            "api_key": "test-secret-value",
            "weight_kg": 2.0,
            "cod_required": False,
        },
    }

    masked = tracing.mask_sensitive_data(data=payload)
    serialized = json.dumps(masked)

    for private_value in (
        "Sender phone",
        "9876543210",
        "12 Main Road",
        "Synthetic Sender",
        "900011",
        "AWB-SYNTHETIC-123",
        "test-secret-value",
    ):
        assert private_value not in serialized
    assert masked["tool_args"]["weight_kg"] == 2.0
    assert masked["tool_args"]["cod_required"] is False
