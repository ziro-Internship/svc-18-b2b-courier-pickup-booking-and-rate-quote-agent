"""Optional, privacy-preserving Langfuse tracing for graph invocations."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import logging
import os
import re
from threading import RLock
from typing import Any, cast

from dotenv import load_dotenv
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.runnables import RunnableConfig

logger = logging.getLogger(__name__)

_TRACE_ENABLED_ENV = "LANGFUSE_TRACING_ENABLED"
_PUBLIC_KEY_ENV = "LANGFUSE_PUBLIC_KEY"
_SECRET_KEY_ENV = "LANGFUSE_SECRET_KEY"
_BASE_URL_ENV = "LANGFUSE_BASE_URL"
_SESSION_HMAC_KEY_ENV = "LANGFUSE_SESSION_HMAC_KEY"
_REDACTED = "[REDACTED]"
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(?:phone|mobile|address|sender|recipient|customer|awb|booking.?id|"
    r"shipment|tracking|pincode|postal|zip|api.?key|token|secret|password|"
    r"credential|authorization|thread.?id|session.?id|user.?id)"
)
_IDENTIFIER_KEY_PATTERN = re.compile(r"(?i)(?:thread.?id|session.?id|user.?id)")
_CLIENT_LOCK = RLock()
_CLIENT: Any | None = None


def mask_sensitive_data(*, data: Any, **_kwargs: Any) -> Any:
    """Redact text and sensitive shipment/contact fields before Langfuse export."""
    if isinstance(data, Mapping):
        masked: dict[str, Any] = {}
        for key, value in data.items():
            key_text = str(key)
            if _SENSITIVE_KEY_PATTERN.search(key_text) and not isinstance(value, bool):
                masked[key_text] = _REDACTED
            else:
                masked[key_text] = mask_sensitive_data(data=value)
        return masked
    if isinstance(data, (list, tuple)):
        return [mask_sensitive_data(data=item) for item in data]
    if isinstance(data, str):
        return _REDACTED
    if data is None or isinstance(data, (bool, int, float)):
        return data
    return _REDACTED


def _session_id(thread_id: str, secret: str) -> str:
    message = f"svc18:langfuse-session:v1:{thread_id}".encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"svc18-{digest}"


def _pseudonymize_trace_data(
    data: Any,
    *,
    thread_id: str,
    session_id: str,
) -> Any:
    if isinstance(data, Mapping):
        return {
            key: (
                session_id
                if _IDENTIFIER_KEY_PATTERN.search(str(key)) and value is not None
                else _pseudonymize_trace_data(
                    value,
                    thread_id=thread_id,
                    session_id=session_id,
                )
            )
            for key, value in data.items()
        }
    if isinstance(data, list):
        return [
            _pseudonymize_trace_data(
                item,
                thread_id=thread_id,
                session_id=session_id,
            )
            for item in data
        ]
    if isinstance(data, tuple):
        return tuple(
            _pseudonymize_trace_data(
                item,
                thread_id=thread_id,
                session_id=session_id,
            )
            for item in data
        )
    if isinstance(data, str) and thread_id:
        return data.replace(thread_id, session_id)
    return data


def _create_privacy_safe_handler(
    handler_type: type,
    *,
    thread_id: str,
    session_id: str,
) -> Any:
    class PrivacySafeHandler(handler_type):
        def __getattribute__(self, name: str) -> Any:
            attribute = super().__getattribute__(name)
            if not name.startswith("on_") or not callable(attribute):
                return attribute

            def invoke(*args: Any, **kwargs: Any) -> Any:
                safe_args = _pseudonymize_trace_data(
                    args,
                    thread_id=thread_id,
                    session_id=session_id,
                )
                safe_kwargs = _pseudonymize_trace_data(
                    kwargs,
                    thread_id=thread_id,
                    session_id=session_id,
                )
                return attribute(*safe_args, **safe_kwargs)

            return invoke

    return PrivacySafeHandler()


def _load_langfuse_components() -> tuple[Any, Any, Any]:
    from langfuse import Langfuse, get_client
    from langfuse.langchain import CallbackHandler

    return Langfuse, get_client, CallbackHandler


def _read_configuration() -> dict[str, str] | None:
    load_dotenv()
    if os.getenv(_TRACE_ENABLED_ENV, "").strip().lower() != "true":
        return None

    names = (
        _PUBLIC_KEY_ENV,
        _SECRET_KEY_ENV,
        _BASE_URL_ENV,
        _SESSION_HMAC_KEY_ENV,
    )
    values = {name: os.getenv(name, "").strip() for name in names}
    if any(not value for value in values.values()):
        return None
    return values


def _get_masked_client(
    configuration: Mapping[str, str],
    langfuse_class: Any,
    get_client: Any,
) -> Any:
    global _CLIENT

    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT

        langfuse_class(
            public_key=configuration[_PUBLIC_KEY_ENV],
            secret_key=configuration[_SECRET_KEY_ENV],
            base_url=configuration[_BASE_URL_ENV],
            tracing_enabled=True,
            mask=mask_sensitive_data,
        )
        client = get_client()
        resources = getattr(client, "_resources", None)
        if getattr(resources, "mask", None) is not mask_sensitive_data:
            raise RuntimeError("Langfuse masking was not initialized.")
        if not callable(getattr(client, "flush", None)):
            raise RuntimeError("Langfuse client does not support flush.")
        _CLIENT = client
        return client


def _add_handler(
    existing: Any,
    handler: Any,
    handler_type: type,
) -> list[Any] | BaseCallbackManager | None:
    if existing is None:
        return [handler]
    if isinstance(existing, list):
        callbacks = [item for item in existing if not isinstance(item, handler_type)]
        callbacks.append(handler)
        return callbacks
    if isinstance(existing, BaseCallbackManager):
        callbacks = existing.copy()
        callbacks.handlers = [
            item for item in callbacks.handlers if not isinstance(item, handler_type)
        ]
        callbacks.inheritable_handlers = [
            item
            for item in callbacks.inheritable_handlers
            if not isinstance(item, handler_type)
        ]
        callbacks.add_handler(handler, inherit=True)
        return callbacks
    return None


def with_langfuse_tracing(
    config: RunnableConfig | None = None,
) -> RunnableConfig:
    """Copy a graph config and attach one safe Langfuse callback when enabled."""
    updated: dict[str, Any] = dict(config or {})
    try:
        configuration = _read_configuration()
        if configuration is None:
            return cast(RunnableConfig, updated)

        configurable = updated.get("configurable")
        thread_id = configurable.get("thread_id") if isinstance(configurable, Mapping) else None
        if not isinstance(thread_id, str) or not thread_id.strip():
            return cast(RunnableConfig, updated)

        metadata_value = updated.get("metadata")
        if metadata_value is not None and not isinstance(metadata_value, Mapping):
            return cast(RunnableConfig, updated)

        langfuse_class, get_client, handler_type = _load_langfuse_components()
        _get_masked_client(configuration, langfuse_class, get_client)

        session_id = _session_id(
            thread_id,
            configuration[_SESSION_HMAC_KEY_ENV],
        )
        safe_metadata = _pseudonymize_trace_data(
            dict(metadata_value or {}),
            thread_id=thread_id,
            session_id=session_id,
        )
        safe_metadata["langfuse_session_id"] = session_id
        safe_metadata["langfuse_trace_name"] = "svc18.graph.invoke"
        if "langfuse_tags" in safe_metadata:
            safe_metadata["langfuse_tags"] = ["svc18"]

        # LangGraph adds thread_id to callback metadata; pseudonymizing it here
        # keeps Langfuse resume correlation while preserving the local thread_id.
        handler = _create_privacy_safe_handler(
            handler_type,
            thread_id=thread_id,
            session_id=session_id,
        )
        handler.raise_error = False

        callbacks = _add_handler(
            updated.get("callbacks"),
            handler,
            handler_type,
        )
        if callbacks is None:
            return cast(RunnableConfig, updated)

        updated["callbacks"] = callbacks
        updated["metadata"] = safe_metadata
        return cast(RunnableConfig, updated)
    except Exception as exc:
        logger.warning(
            "Langfuse tracing setup failed (%s); continuing without tracing.",
            type(exc).__name__,
        )
        return cast(RunnableConfig, dict(config or {}))


def flush_langfuse() -> bool:
    """Flush the configured Langfuse client without affecting agent execution."""
    with _CLIENT_LOCK:
        client = _CLIENT
    if client is None:
        return False
    try:
        client.flush()
    except Exception as exc:
        logger.warning(
            "Langfuse flush failed (%s); continuing without tracing.",
            type(exc).__name__,
        )
        return False
    return True
