"""Read-only retrieval over explicitly illustrative courier-policy documents."""
from functools import lru_cache
import re
from typing import Any

from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore

from app.policies.index import (
    POLICY_DISCLAIMER,
    PolicyConfigurationError,
    PolicyEmbeddingError,
    PolicyIndexError,
    NoPolicyDocumentsError,
    create_policy_index,
    search_policy_index,
)

POLICY_RESULT_COUNT = 3
# Provisional cosine floor; it is not calibrated against live Gemini embeddings.
MINIMUM_SIMILARITY_SCORE = 0.35
_POLICY_TOPIC_TERMS = {
    "Prohibited and restricted goods": frozenset(
        {"prohibited", "restricted", "banned", "forbidden"}
    ),
    "Packaging and labeling": frozenset(
        {
            "packaging",
            "package",
            "packing",
            "pack",
            "wrap",
            "wrapping",
            "label",
            "labeling",
            "labelling",
            "fragile",
        }
    ),
    "Lost or damaged shipment claims": frozenset(
        {
            "claim",
            "claims",
            "lost",
            "missing",
            "damaged",
            "damage",
            "compensation",
            "reimbursement",
            "liability",
        }
    ),
}


@lru_cache(maxsize=1)
def _get_policy_index() -> InMemoryVectorStore:
    return create_policy_index()


def _unavailable_result(message: str, reason: str) -> dict[str, Any]:
    return {
        "status": "UNAVAILABLE",
        "reason": reason,
        "message": message,
        "sample_policy": True,
    }


def _no_relevant_policy_result() -> dict[str, Any]:
    return {
        "status": "NO_RELEVANT_POLICY",
        "message": (
            "No relevant sample-policy evidence was found. I cannot state a policy; "
            "please confirm with the official courier company."
        ),
        "sample_policy": True,
        "results": [],
    }


def search_policy_documents(
    query: str,
    *,
    index: InMemoryVectorStore | None = None,
) -> dict[str, Any]:
    """Search policies and return excerpts with traceable sample citations."""
    if not isinstance(query, str) or not query.strip():
        return {
            "status": "INVALID_INPUT",
            "message": "Provide a non-empty policy question.",
            "sample_policy": True,
        }

    query_terms = set(re.findall(r"[a-z]+", query.lower()))
    query_policy_types = {
        policy_type
        for policy_type, topic_terms in _POLICY_TOPIC_TERMS.items()
        if query_terms.intersection(topic_terms)
    }
    if not query_policy_types:
        return _no_relevant_policy_result()

    try:
        store = index if index is not None else _get_policy_index()
        matches = search_policy_index(store, query.strip(), k=POLICY_RESULT_COUNT)
    except NoPolicyDocumentsError:
        matches = []
    except PolicyConfigurationError:
        return _unavailable_result(
            "Policy search is unavailable because Gemini embeddings are not configured. "
            "I cannot verify a policy answer; check the official courier-company policy.",
            "embedding_configuration",
        )
    except PolicyEmbeddingError:
        return _unavailable_result(
            "Policy search is temporarily unavailable. I cannot verify a policy answer; "
            "check the official courier-company policy.",
            "embedding_failure",
        )
    except PolicyIndexError:
        return _unavailable_result(
            "The sample-policy index is unavailable. I cannot verify a policy answer; "
            "check the official courier-company policy.",
            "policy_index_failure",
        )

    relevant = [
        (document, score)
        for document, score in matches
        if score >= MINIMUM_SIMILARITY_SCORE
        and document.metadata.get("policy_type") in query_policy_types
    ]
    if not relevant:
        return _no_relevant_policy_result()

    results = []
    for document, score in relevant:
        metadata = document.metadata
        source = str(metadata.get("source", "unknown source"))
        section = str(metadata.get("section", "unspecified section"))
        version = str(metadata.get("version", "unspecified version"))
        results.append(
            {
                "excerpt": document.page_content.strip(),
                "source": source,
                "section": section,
                "version": version,
                "sample_policy": metadata.get("sample_policy") is True,
                "policy_label": str(metadata.get("policy_label", POLICY_DISCLAIMER)),
                "similarity_score": round(float(score), 4),
                "citation": f"{source} — {section} (version {version}; sample data, not official)",
            }
        )
    return {
        "status": "FOUND",
        "message": "Retrieved sample-policy excerpts. Treat them as illustrative, not official rules.",
        "sample_policy": True,
        "results": results,
    }


@tool
def search_policy(query: str) -> dict[str, Any]:
    """Search sample courier policies and return cited excerpts, never official advice."""
    return search_policy_documents(query)
