"""Document indexing: build / load a Chroma-backed vector index."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from uuid import UUID, uuid4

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


def _state_path() -> Path:
    return Path(config.CHROMA_PERSIST_DIR) / "active-index.json"


def _read_store_state() -> dict | None:
    path = _state_path()
    if not path.exists():
        return None

    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise RuntimeError(f"Invalid index state in {path}")
    for key in ("active", "previous"):
        store_id = state.get(key)
        if store_id is None and key == "previous":
            continue
        if store_id == "root":
            continue
        try:
            if UUID(hex=store_id).hex != store_id:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid index state in {path}") from exc
    return state


def _store_path(store_id: str) -> Path:
    root = Path(config.CHROMA_PERSIST_DIR)
    if store_id == "root":
        return root
    return root / "_indexes" / store_id


def _write_store_state(active: str, previous: str | None) -> None:
    path = _state_path()
    temporary_path = path.with_name(f"{path.stem}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps({"active": active, "previous": previous}),
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _chroma_client(persist_dir: Path | None = None) -> chromadb.PersistentClient:
    path = persist_dir or _store_path(
        (_read_store_state() or {}).get("active", "root")
    )
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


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

    Each index generation has an isolated Chroma store. The active-store pointer
    changes only after the new index is validated, leaving existing handles on
    their original store until the next rebuild.
    """
    data_path = data_path or config.DATA_DIR
    setup_llm_and_embeddings()

    documents = _load_documents(data_path)
    if not documents:
        return None

    state = _read_store_state()
    current_store_id = state["active"] if state is not None else "root"
    current_client = _chroma_client(_store_path(current_store_id))
    current = _get_collection(current_client, config.CHROMA_COLLECTION_NAME)
    previous_store_id = state.get("previous") if state is not None else None

    new_store_id = uuid4().hex
    client = _chroma_client(_store_path(new_store_id))
    staging_name = config.CHROMA_COLLECTION_NAME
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

        vector_count = staging.count()
        if previous_store_id is not None and previous_store_id != current_store_id:
            previous_client = _chroma_client(_store_path(previous_store_id))
            _drop_collection(previous_client, config.CHROMA_COLLECTION_NAME)
        _write_store_state(
            new_store_id,
            current_store_id if current is not None else None,
        )
    except BaseException:
        _drop_collection(client, staging_name)
        raise

    log.info("Index built (%d vectors)", vector_count)
    return index


def load_existing_index() -> VectorStoreIndex | None:
    """Load a previously persisted index, or return None if none exists."""
    state = _read_store_state()
    store_id = state["active"] if state is not None else "root"
    chroma_path = _store_path(store_id)
    if not chroma_path.exists() or not any(chroma_path.iterdir()):
        return None

    setup_llm_and_embeddings()

    client = _chroma_client(chroma_path)
    collection = _get_collection(client, config.CHROMA_COLLECTION_NAME)
    if collection is None:
        # Recover legacy indexes interrupted during the old two-rename swap.
        collection = _get_collection(client, _previous_name())
        if collection is not None:
            collection.modify(name=config.CHROMA_COLLECTION_NAME)

    if collection is None or collection.count() == 0:
        return None

    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)
