import json
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph import build_graph
from app.policies.index import (
    POLICY_DISCLAIMER,
    NoPolicyDocumentsError,
    PolicyConfigurationError,
    PolicyEmbeddingError,
    chunk_policy_documents,
    create_policy_index,
    load_policy_documents,
)
from app.prompts.system import SYSTEM_PROMPT
from app.tools import TOOLS
from app.tools import policy as policy_module


class KeywordEmbeddings:
    """Deterministic embedding stand-in for tests; makes no network requests."""

    terms = (
        "prohibited",
        "restricted",
        "goods",
        "packaging",
        "labeling",
        "claims",
        "lost",
        "damaged",
    )

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            features = [float(term in lowered) for term in self.terms]
            vectors.append(features + [float(not any(features)), 0.0])
        return vectors

    def embed_query(self, text):
        lowered = text.lower()
        features = [float(term in lowered) for term in self.terms]
        return features + [0.0, float(not any(features))]


class ShipmentOverlapEmbeddings(KeywordEmbeddings):
    terms = KeywordEmbeddings.terms + ("shipment",)


def test_policy_documents_load_with_sample_citation_metadata():
    documents = load_policy_documents()

    assert {document.metadata["source"] for document in documents} == {
        "data/policies/sample_prohibited_goods.md",
        "data/policies/sample_packaging_rules.md",
        "data/policies/sample_shipment_claims.md",
    }
    assert all(document.metadata["sample_policy"] is True for document in documents)
    assert all(document.metadata["policy_label"] == POLICY_DISCLAIMER for document in documents)
    assert all(document.metadata["version"] == "sample-1.0" for document in documents)
    assert all(document.metadata["section"] for document in documents)


def test_policy_chunking_respects_size_and_preserves_metadata():
    documents = load_policy_documents()
    chunks = chunk_policy_documents(documents, chunk_size=180, chunk_overlap=20)

    assert chunks
    for chunk in chunks:
        assert len(chunk.page_content) <= 180
        assert chunk.metadata["source"]
        assert chunk.metadata["section"]
        assert chunk.metadata["version"]
        assert chunk.metadata["sample_policy"] is True
        assert chunk.metadata["policy_label"] == POLICY_DISCLAIMER


def test_empty_policy_directory_is_reported(tmp_path):
    with pytest.raises(NoPolicyDocumentsError):
        load_policy_documents(Path(tmp_path))


def test_policy_search_returns_relevant_excerpt_and_citation(monkeypatch):
    index = create_policy_index(embeddings=KeywordEmbeddings())
    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: index)

    result = policy_module.search_policy.invoke({"query": "prohibited goods"})

    assert result["status"] == "FOUND"
    assert result["sample_policy"] is True
    assert result["results"]
    citation = result["results"][0]
    assert citation["source"] == "data/policies/sample_prohibited_goods.md"
    assert citation["section"]
    assert citation["version"] == "sample-1.0"
    assert citation["sample_policy"] is True
    assert citation["policy_label"] == POLICY_DISCLAIMER
    assert citation["source"] in citation["citation"]
    assert citation["section"] in citation["citation"]
    assert citation["version"] in citation["citation"]
    assert citation["excerpt"]


def test_policy_search_returns_explicit_no_relevant_result(monkeypatch):
    index = create_policy_index(embeddings=KeywordEmbeddings())
    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: index)

    result = policy_module.search_policy.invoke({"query": "quantum marmot"})

    assert result["status"] == "NO_RELEVANT_POLICY"
    assert result["results"] == []
    assert "cannot state a policy" in result["message"]
    assert "official courier company" in result["message"]


def test_relevant_policy_topic_returns_evidence():
    index = create_policy_index(embeddings=ShipmentOverlapEmbeddings())

    result = policy_module.search_policy_documents(
        "What is the claims policy for a lost shipment?",
        index=index,
    )

    assert result["status"] == "FOUND"
    assert result["results"]
    assert all(
        "claims" in item["source"] or "claims" in item["section"].lower()
        for item in result["results"]
    )


def test_unrelated_query_returns_no_policy_evidence():
    index = create_policy_index(embeddings=ShipmentOverlapEmbeddings())

    result = policy_module.search_policy_documents("quantum marmot", index=index)

    assert result["status"] == "NO_RELEVANT_POLICY"
    assert result["results"] == []


def test_ambiguous_generic_shipment_query_fails_closed():
    index = create_policy_index(embeddings=ShipmentOverlapEmbeddings())

    result = policy_module.search_policy_documents("shipment policy", index=index)

    assert result["status"] == "NO_RELEVANT_POLICY"
    assert result["results"] == []


def test_overlapping_generic_word_does_not_make_unrelated_query_evidence():
    index = create_policy_index(embeddings=ShipmentOverlapEmbeddings())
    raw_matches = index.similarity_search_with_score("shipment rate card", k=3)
    assert raw_matches
    assert raw_matches[0][1] >= policy_module.MINIMUM_SIMILARITY_SCORE

    result = policy_module.search_policy_documents("shipment rate card", index=index)

    assert result["status"] == "NO_RELEVANT_POLICY"
    assert result["results"] == []


def test_high_similarity_result_from_another_policy_topic_is_rejected():
    class ClaimsOnlyIndex:
        def similarity_search_with_score(self, _query, *, k):
            document = Document(
                page_content="Illustrative lost-shipment claims sample excerpt.",
                metadata={
                    "source": "data/policies/sample_shipment_claims.md",
                    "section": "Illustrative information gathering",
                    "version": "sample-1.0",
                    "policy_type": "Lost or damaged shipment claims",
                    "sample_policy": True,
                    "policy_label": POLICY_DISCLAIMER,
                },
            )
            return [(document, 0.99)]

    result = policy_module.search_policy_documents(
        "What are the packaging rules?",
        index=ClaimsOnlyIndex(),
    )

    assert result["status"] == "NO_RELEVANT_POLICY"
    assert result["results"] == []


@pytest.mark.parametrize(
    ("score", "expected_status"),
    [
        (policy_module.MINIMUM_SIMILARITY_SCORE - 0.0001, "NO_RELEVANT_POLICY"),
        (policy_module.MINIMUM_SIMILARITY_SCORE, "FOUND"),
    ],
)
def test_similarity_floor_rejects_below_threshold_and_accepts_boundary(
    score,
    expected_status,
):
    class FixedScoreIndex:
        def similarity_search_with_score(self, _query, *, k):
            document = Document(
                page_content="Illustrative prohibited-goods sample excerpt.",
                metadata={
                    "source": "data/policies/sample_prohibited_goods.md",
                    "section": "Illustrative handling example",
                    "version": "sample-1.0",
                    "policy_type": "Prohibited and restricted goods",
                    "sample_policy": True,
                    "policy_label": POLICY_DISCLAIMER,
                },
            )
            return [(document, score)]

    result = policy_module.search_policy_documents(
        "What goods are prohibited?",
        index=FixedScoreIndex(),
    )

    assert result["status"] == expected_status


def test_missing_google_api_key_returns_safe_unavailable_result(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    policy_module._get_policy_index.cache_clear()

    result = policy_module.search_policy.invoke({"query": "packaging rules"})

    assert result["status"] == "UNAVAILABLE"
    assert result["reason"] == "embedding_configuration"
    assert "cannot verify a policy answer" in result["message"]
    assert "GOOGLE_API_KEY is not configured" not in result["message"]


def test_embedding_failures_are_wrapped_without_exposing_provider_details(monkeypatch):
    class FailingEmbeddings:
        def embed_documents(self, _texts):
            raise RuntimeError("sensitive provider detail")

        def embed_query(self, _text):
            raise RuntimeError("sensitive provider detail")

    with pytest.raises(PolicyEmbeddingError) as error:
        create_policy_index(embeddings=FailingEmbeddings())
    assert "sensitive provider detail" not in str(error.value)

    class FailingIndex:
        def similarity_search_with_score(self, _query, *, k):
            raise RuntimeError("sensitive provider detail")

    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: FailingIndex())
    result = policy_module.search_policy.invoke({"query": "shipment claims"})

    assert result["status"] == "UNAVAILABLE"
    assert result["reason"] == "embedding_failure"
    assert "sensitive provider detail" not in str(result)


def test_search_policy_is_registered_and_prompt_requires_cited_evidence():
    assert "search_policy" in {registered_tool.name for registered_tool in TOOLS}
    assert "call `search_policy` before answering" in SYSTEM_PROMPT
    assert "Do not infer or invent policy details" in SYSTEM_PROMPT


def test_gemini_agent_tool_cycle_receives_policy_citations(monkeypatch):
    index = create_policy_index(embeddings=KeywordEmbeddings())
    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: index)

    class ScriptedLLM:
        def bind_tools(self, tools):
            self.tool_names = {registered_tool.name for registered_tool in tools}
            return self

        def invoke(self, messages):
            policy_messages = [
                message
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "search_policy"
            ]
            if not policy_messages:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_policy",
                            "args": {"query": "prohibited goods"},
                            "id": "policy-search-1",
                        }
                    ],
                )
            result = json.loads(policy_messages[-1].content)
            assert result["status"] == "FOUND"
            assert result["results"][0]["citation"]
            return AIMessage(content="Illustrative sample guidance.")

    llm = ScriptedLLM()
    graph = build_graph(llm=llm)
    result = graph.invoke(
        {"messages": [HumanMessage(content="What does the sample say about prohibited goods?")]},
        {"configurable": {"thread_id": "policy-tool-cycle"}},
    )

    assert "search_policy" in llm.tool_names
    tool_message = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "search_policy"
    )
    assert json.loads(tool_message.content)["results"][0]["source"] == (
        "data/policies/sample_prohibited_goods.md"
    )
    assert "data/policies/sample_prohibited_goods.md" in result["messages"][-1].content
    assert POLICY_DISCLAIMER in result["messages"][-1].content


def test_graph_returns_no_evidence_fallback_without_another_model_answer(monkeypatch):
    class NoMatchIndex:
        def similarity_search_with_score(self, _query, *, k):
            return []

    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: NoMatchIndex())

    class ScriptedLLM:
        def __init__(self):
            self.invocation_count = 0

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            self.invocation_count += 1
            if self.invocation_count > 1:
                raise AssertionError("The model must not answer after a no-evidence result.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policy",
                        "args": {"query": "prohibited goods"},
                        "id": "policy-no-match",
                    }
                ],
            )

    llm = ScriptedLLM()
    graph = build_graph(llm=llm)
    result = graph.invoke(
        {"messages": [HumanMessage(content="What does the sample say about prohibited goods?")]},
        {"configurable": {"thread_id": "policy-no-match"}},
    )

    assert llm.invocation_count == 1
    assert result["messages"][-1].content.startswith("No relevant sample-policy evidence")


@pytest.mark.parametrize(
    "question",
    [
        "What is the claims policy for a lost shipment?",
        "What is the claims policy for lost goods?",
        "What items are prohibited?",
        "How should I package a parcel?",
        "What are the packaging rules for fragile goods?",
    ],
)
def test_policy_questions_reach_search_without_requesting_shipment_details(
    monkeypatch,
    question,
):
    index = create_policy_index(embeddings=KeywordEmbeddings())
    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: index)

    class ScriptedLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            policy_messages = [
                message
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "search_policy"
            ]
            if policy_messages:
                return AIMessage(content="Sample policy guidance.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policy",
                        "args": {"query": question},
                        "id": "policy-question-search",
                    }
                ],
            )

    result = build_graph(llm=ScriptedLLM()).invoke(
        {"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": f"policy-intent-{abs(hash(question))}"}},
    )

    assert any(
        isinstance(message, ToolMessage) and message.name == "search_policy"
        for message in result["messages"]
    )
    assert not result.get("missing_fields")
    assert "Please provide" not in result["messages"][-1].content


def test_policy_question_reaches_search_during_existing_quote_collection(monkeypatch):
    index = create_policy_index(embeddings=KeywordEmbeddings())
    monkeypatch.setattr(policy_module, "_get_policy_index", lambda: index)

    class ScriptedLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            if any(
                isinstance(message, ToolMessage) and message.name == "search_policy"
                for message in messages
            ):
                return AIMessage(content="Sample policy guidance.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policy",
                        "args": {"query": "claims policy for a lost shipment"},
                        "id": "policy-after-quote-search",
                    }
                ],
            )

    graph = build_graph(llm=ScriptedLLM())
    config = {"configurable": {"thread_id": "policy-during-quote"}}
    graph.invoke(
        {"messages": [HumanMessage(content="I need a quote for 5 kg to Delhi.")]},
        config,
    )
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="What is the claims policy for a lost shipment?")
            ]
        },
        config,
    )

    assert any(
        isinstance(message, ToolMessage) and message.name == "search_policy"
        for message in result["messages"]
    )
    assert "Please provide" not in result["messages"][-1].content


@pytest.mark.parametrize(
    ("message", "booking_requested"),
    [
        ("I need a quote for 5 kg to Delhi.", False),
        ("Book a pickup for this parcel.", True),
    ],
)
def test_explicit_quote_and_booking_requests_still_collect_details(
    message,
    booking_requested,
):
    class NeverCalledLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            raise AssertionError("Missing shipment details should be requested first.")

    result = build_graph(llm=NeverCalledLLM()).invoke(
        {"messages": [HumanMessage(content=message)]},
        {"configurable": {"thread_id": f"transaction-intent-{abs(hash(message))}"}},
    )

    assert result["workflow_status"] == "collecting_details"
    assert result["missing_fields"]
    assert result["booking_requested"] is booking_requested
