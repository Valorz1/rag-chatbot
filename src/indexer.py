"""Document indexing: build / load a Chroma-backed vector index."""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from src import config

log = logging.getLogger(__name__)

_settings_configured = False


def setup_llm_and_embeddings() -> None:
    """Configure LlamaIndex global Settings. Idempotent."""
    global _settings_configured
    if _settings_configured:
        return

    Settings.llm = Ollama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_TIMEOUT,
        temperature=config.OLLAMA_TEMPERATURE,
    )
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL,
        device=config.EMBED_DEVICE,
    )
    Settings.chunk_size = config.CHUNK_SIZE
    Settings.chunk_overlap = config.CHUNK_OVERLAP

    _settings_configured = True


def _chroma_client() -> chromadb.PersistentClient:
    Path(config.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)


def _data_files(data_path: str) -> list[Path]:
    path = Path(data_path)
    return [p for p in path.iterdir() if p.is_file()] if path.is_dir() else []


def _load_documents(data_path: str):
    path = Path(data_path)
    if not path.exists():
        log.warning("Data directory %s does not exist", data_path)
        return None
    files = _data_files(data_path)
    if not files:
        log.warning("No files found in %s", data_path)
        return None
    log.info("Loading %d file(s) from %s", len(files), data_path)
    # exclude_hidden=False so paths containing a dotted component (e.g. running inside a
    # `.claude/worktrees/...` dir) don't get filtered out.
    # raise_on_error: a file that fails to parse must fail the build, not silently vanish.
    docs = SimpleDirectoryReader(data_path, exclude_hidden=False, raise_on_error=True).load_data()
    log.info("Parsed %d document chunks", len(docs))
    return docs


def _get_collection(client, name: str):
    try:
        return client.get_collection(name)
    except Exception:  # chroma raises NotFoundError or ValueError depending on version
        return None


def _drop_collection(client, name: str) -> None:
    if _get_collection(client, name) is not None:
        client.delete_collection(name)


def _previous_name() -> str:
    return f"{config.CHROMA_COLLECTION_NAME}_previous"


def create_index(data_path: str | None = None) -> VectorStoreIndex | None:
    """Build (or rebuild) the index from the data directory.

    The new index is built and validated in a staging collection, then swapped in.
    On any failure the current index is left as it was. The replaced index is kept
    until the next rebuild, so queries already running against it still work.
    """
    data_path = data_path or config.DATA_DIR
    setup_llm_and_embeddings()

    documents = _load_documents(data_path)
    if not documents:
        return None

    client = _chroma_client()
    staging_name = f"{config.CHROMA_COLLECTION_NAME}_staging"
    _drop_collection(client, staging_name)  # left over from an interrupted build
    staging = client.create_collection(staging_name)
    try:
        storage_context = StorageContext.from_defaults(
            vector_store=ChromaVectorStore(chroma_collection=staging)
        )
        log.info("Embedding %d documents", len(documents))
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )
        expected = {d.metadata.get("file_name") for d in documents if d.text.strip()}
        indexed = {m.get("file_name") for m in staging.get(include=["metadatas"])["metadatas"]}
        if not expected or not expected <= indexed:
            raise RuntimeError(f"new index is incomplete; missing: {sorted(expected - indexed) or 'all'}")
        _swap_in(client, staging)
    except BaseException:
        _drop_collection(client, staging_name)
        raise

    log.info("Index built (%d vectors)", staging.count())
    return index


def _swap_in(client, staging) -> None:
    current = _get_collection(client, config.CHROMA_COLLECTION_NAME)
    if current is not None:
        _drop_collection(client, _previous_name())
        current.modify(name=_previous_name())
    try:
        staging.modify(name=config.CHROMA_COLLECTION_NAME)
    except BaseException:
        if current is not None:
            current.modify(name=config.CHROMA_COLLECTION_NAME)
        raise


def load_existing_index() -> VectorStoreIndex | None:
    """Load a previously persisted index, or return None if none exists."""
    chroma_path = Path(config.CHROMA_PERSIST_DIR)
    if not chroma_path.exists() or not any(chroma_path.iterdir()):
        return None

    setup_llm_and_embeddings()

    client = _chroma_client()
    collection = _get_collection(client, config.CHROMA_COLLECTION_NAME)
    if collection is None:
        # The process died between the two renames of a swap: restore the old index.
        collection = _get_collection(client, _previous_name())
        if collection is not None:
            collection.modify(name=config.CHROMA_COLLECTION_NAME)

    if collection is None or collection.count() == 0:
        return None

    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)
