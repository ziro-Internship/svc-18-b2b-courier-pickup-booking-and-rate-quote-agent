from types import SimpleNamespace

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langgraph.types import Command

from evals import run_evals


def test_eval_direct_graph_invocations_get_one_consistent_trace_config(
    monkeypatch,
):
    seen_configs = []
    graph_configs = []

    class FakeGraph:
        def invoke(self, _input, config):
            graph_configs.append(config)
            return {"messages": []}

    def trace_config(config):
        traced = dict(config)
        traced["callbacks"] = [BaseCallbackHandler()]
        traced["metadata"] = {"langfuse_session_id": "opaque-eval-session"}
        seen_configs.append(traced)
        return traced

    monkeypatch.setattr(run_evals, "with_langfuse_tracing", trace_config)
    monkeypatch.setattr(run_evals, "build_graph", lambda **_kwargs: FakeGraph())
    monkeypatch.setattr(
        run_evals,
        "_database_snapshot",
        lambda _path: {"booking_count": 0, "slot_booked_counts": {}},
    )
    monkeypatch.setattr(run_evals, "_state_snapshot", lambda *_args: {})
    monkeypatch.setattr(run_evals, "_check_case", lambda *_args: [])

    case = {
        "id": "tracing-test-case",
        "category": "missing_information",
        "turns": ["first synthetic turn", "second synthetic turn"],
        "expected_behaviors": [],
        "test_setup": {},
        "api_actions": [],
    }

    record = run_evals._run_case(case, llm=object())

    assert record["status"] == "passed"
    assert len(seen_configs) == 2
    assert graph_configs == seen_configs
    thread_ids = {
        config["configurable"]["thread_id"]
        for config in graph_configs
    }
    assert len(thread_ids) == 1
    assert all(
        config["metadata"]["langfuse_session_id"] == "opaque-eval-session"
        for config in graph_configs
    )
    assert all(len(config["callbacks"]) == 1 for config in graph_configs)


def test_eval_approval_uses_api_tracing_once(monkeypatch):
    import app.api as api_module

    api_trace_configs = []

    class TraceProbe(BaseCallbackHandler):
        pass

    def api_trace_config(config):
        traced = dict(config)
        traced["callbacks"] = [TraceProbe()]
        traced["metadata"] = {"langfuse_session_id": "opaque-approval-session"}
        api_trace_configs.append(traced)
        return traced

    class FakeGraph:
        def get_state(self, _config):
            interruption = SimpleNamespace(
                value={"type": "booking_approval", "message": "approval pending"}
            )
            task = SimpleNamespace(interrupts=[interruption])
            return SimpleNamespace(tasks=[task], values={})

        def invoke(self, command, config):
            assert isinstance(command, Command)
            self.command = command
            self.config = config
            return {"messages": [AIMessage(content="resumed")]}

    graph = FakeGraph()
    monkeypatch.setattr(api_module, "with_langfuse_tracing", api_trace_config)
    monkeypatch.setattr(
        run_evals,
        "with_langfuse_tracing",
        lambda _config: pytest.fail("runner must not trace API approval twice"),
    )

    status, body = run_evals._post_approval(
        graph,
        "eval-approval-thread",
        True,
    )

    assert status == 200
    assert body["reply"] == "resumed"
    assert len(api_trace_configs) == 1
    assert graph.config["configurable"]["thread_id"] == "eval-approval-thread"
    assert graph.config["metadata"]["langfuse_session_id"] == "opaque-approval-session"
    assert len(graph.config["callbacks"]) == 1


def test_evaluator_flushes_traces_when_case_execution_raises(
    monkeypatch,
    tmp_path,
):
    case = {
        "id": "synthetic-failure-case",
        "category": "missing_information",
        "turns": ["synthetic input"],
        "expected_tools": [],
        "expected_behaviors": [],
    }
    monkeypatch.setattr(run_evals, "_load_cases", lambda: [case])
    monkeypatch.setattr(run_evals, "_offline_safe", lambda _case: True)
    monkeypatch.setattr(
        run_evals,
        "_model_unavailable_reason",
        lambda _case, **_kwargs: None,
    )

    def fail_case(*_args):
        raise RuntimeError("synthetic case failure")

    flush_calls = []
    monkeypatch.setattr(run_evals, "_run_case", fail_case)
    monkeypatch.setattr(
        run_evals,
        "flush_langfuse",
        lambda: flush_calls.append(True),
    )
    monkeypatch.setattr(run_evals, "RESULTS_PATH", tmp_path / "results.json")

    with pytest.raises(RuntimeError, match="synthetic case failure"):
        run_evals.main(["--dry-run"])

    assert flush_calls == [True]
