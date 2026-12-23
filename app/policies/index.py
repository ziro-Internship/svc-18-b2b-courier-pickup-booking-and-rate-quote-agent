"""Load and index explicitly illustrative courier-policy documents."""
from pathlib import Path
import os
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

POLICY_DOCUMENTS_DIR = Path(__file__).resolve().parents[2] / "data" / "policies"
POLICY_DISCLAIMER = "SAMPLE DATA — NOT OFFICIAL COURIER-COMPANY RULES."
GOOGLE_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120

_VERSION_PATTERN = re.compile(r"(?m)^Version:\s*(\S+)\s*$")
_POLICY_TYPE_PATTERN = re.compile(r"(?m)^Policy type:\s*(.+?)\s*$")


class PolicyIndexError(RuntimeError):
    """Base error for safely reportable policy-index failures."""


class PolicyConfigurationError(PolicyIndexError):
    """The Gemini embedding provider is not configured or installed."""


class NoPolicyDocumentsError(PolicyIndexError):
    """No sample policy documents are available to index."""


class PolicyCorpusError(PolicyIndexError):
    """A policy document is unreadable or missing required sample metadata."""


class PolicyEmbeddingError(PolicyIndexError):
    """The embedding provider failed while indexing or searching."""


def load_policy_documents(
    policy_dir: Path | None = None,
) -> list[Document]:
    """Load Markdown policies as section documents with citation metadata."""
    root = Path(policy_dir) if policy_dir is not None else POLICY_DOCUMENTS_DIR
    paths = sorted(root.glob("*.md"))
    if not paths:
        raise NoPolicyDocumentsError("No sample policy documents were found.")

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")],
        strip_headers=False,
    )
    documents: list[Document] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise PolicyCorpusError("A sample policy document could not be read.") from exc

        version_match = _VERSION_PATTERN.search(text)
        policy_type_match = _POLICY_TYPE_PATTERN.search(text)
        if POLICY_DISCLAIMER not in text or version_match is None or policy_type_match is None:
            raise PolicyCorpusError(
                f"{path.name} must include the sample disclaimer, version, and policy type."
            )

        try:
            sections = markdown_splitter.split_text(text)
        except Exception as exc:
            raise PolicyCorpusError("A sample policy document could not be split into sections.") from exc
        if not sections:
            sections = [Document(page_content=text)]

        source = f"data/policies/{path.name}"
        for section_doc in sections:
            section = (
                section_doc.metadata.get("section")
                or section_doc.metadata.get("title")
                or "Overview"
            )
            documents.append(
                Document(
                    page_content=section_doc.page_content,
                    metadata={
                        "source": source,
                        "section": section,
                        "version": version_match.group(1),
                        "policy_type": policy_type_match.group(1),
                        "sample_policy": True,
                        "policy_label": POLICY_DISCLAIMER,
                        **section_doc.metadata,
                    },
                )
            )
    return documents


def chunk_policy_documents(
    documents: list[Document],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split policy sections into bounded chunks while retaining metadata."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and chunk_overlap smaller than chunk_size.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def _google_embeddings() -> Embeddings:
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        raise PolicyConfigurationError(
            "GOOGLE_API_KEY is not configured; Gemini policy embeddings are unavailable."
        )
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as exc:
        raise PolicyConfigurationError(
            "Install langchain-google-genai to use Gemini policy embeddings."
        ) from exc
    try:
        return GoogleGenerativeAIEmbeddings(model=GOOGLE_EMBEDDING_MODEL)
    except Exception as exc:
        raise PolicyConfigurationError(
            "Gemini policy embeddings could not be configured."
        ) from exc


def create_policy_index(
    *,
    embeddings: Embeddings | Any | None = None,
    policy_dir: Path | None = None,
) -> InMemoryVectorStore:
    """Build an in-memory vector index; embeddings can be injected in tests."""
    documents = load_policy_documents(policy_dir)
    chunks = chunk_policy_documents(documents)
    if embeddings is None:
        embeddings = _google_embeddings()
    try:
        return InMemoryVectorStore.from_documents(chunks, embeddings)
    except Exception as exc:
        raise PolicyEmbeddingError(
            "Gemini policy embeddings failed while building the sample-policy index."
        ) from exc


def search_policy_index(
    index: InMemoryVectorStore,
    query: str,
    *,
    k: int = 3,
) -> list[tuple[Document, float]]:
    """Run cosine-similarity search and wrap provider failures safely."""
    try:
        return index.similarity_search_with_score(query, k=k)
    except Exception as exc:
        raise PolicyEmbeddingError(
            "Policy vector search or embeddings failed while searching sample policies."
        ) from exc
