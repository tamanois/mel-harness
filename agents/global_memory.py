"""Durable cross-run global memory backed by a local ChromaDB collection.

The agent curates what to remember (``save``), fixes it (``update``) or forgets it
(``forget``) and retrieves it semantically (``recall``). Storage is one persistent
ChromaDB collection under ``llm_agent_dir``, so it survives every task: the executor
reads and writes it, the planner and the task reviewer read it.

Embeddings come from Chroma's embedding functions. ``local`` (the default) uses the
bundled all-MiniLM-L6-v2 ONNX model on CPU with no API call; the first use downloads
the model once. This module never imports litellm.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import Settings

LOGGER = logging.getLogger(__name__)

COLLECTION_NAME = "global_memory"
#: Default ``kind`` when the model does not supply one.
DEFAULT_KIND = "note"


class GlobalMemory:
    """A durable, cross-run memory backed by one local ChromaDB collection."""

    def __init__(
        self,
        path: str | Path,
        *,
        embedding_function: Any | None = None,
        content_max_chars: int = 2_000,
        recall_k: int = 5,
        recall_max_chars: int = 10_000,
        dedupe_threshold: float = 0.90,
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        from chromadb.utils import embedding_functions

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.content_max_chars = max(1, int(content_max_chars))
        self.recall_k = max(1, int(recall_k))
        self.recall_max_chars = max(0, int(recall_max_chars))
        self.dedupe_threshold = float(dedupe_threshold)
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=embedding_function
            or embedding_functions.DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "GlobalMemory":
        """Build the store at ``llm_agent_dir/<global dir>`` from the settings."""
        folder = settings.llm_agent_global_memory_dir.strip() or "global-memory"
        path = settings.llm_agent_dir / folder
        return cls(
            path,
            embedding_function=_embedding_function(settings),
            content_max_chars=settings.llm_agent_global_memory_content_max_chars,
            recall_k=settings.llm_agent_global_memory_recall_k,
            recall_max_chars=settings.llm_agent_global_memory_recall_max_chars,
            dedupe_threshold=settings.llm_agent_global_memory_dedupe_threshold,
        )

    # ----------------------------------------------------------------- public

    def save(
        self,
        content: str,
        *,
        kind: str = DEFAULT_KIND,
        source_task_id: str = "",
        source_run_id: str = "",
    ) -> dict[str, Any]:
        """Persist a durable fact, updating the nearest near-duplicate when one exists."""
        text = self._normalize_content(content)
        category = (kind or "").strip() or DEFAULT_KIND
        duplicate = self._nearest_duplicate(text)
        if duplicate:
            current = self._metadata(duplicate)
            metadata = {
                "kind": category,
                "ts": str(current.get("ts") or _stamp()),
                "updated_ts": _stamp(),
                "source_task_id": str(
                    current.get("source_task_id") or source_task_id or ""
                ),
                "source_run_id": str(current.get("source_run_id") or source_run_id or ""),
            }
            self._collection.update(
                ids=[duplicate], documents=[text], metadatas=[metadata]
            )
            LOGGER.info(
                "global memory updated id=%s kind=%s chars=%d", duplicate, category, len(text)
            )
            return {"action": "save", "id": duplicate, "kind": category, "updated": True}

        record_id = uuid.uuid4().hex[:16]
        now = _stamp()
        metadata = {
            "kind": category,
            "ts": now,
            "updated_ts": now,
            "source_task_id": source_task_id or "",
            "source_run_id": source_run_id or "",
        }
        self._collection.upsert(
            ids=[record_id], documents=[text], metadatas=[metadata]
        )
        LOGGER.info("global memory saved id=%s kind=%s chars=%d", record_id, category, len(text))
        return {"action": "save", "id": record_id, "kind": category, "updated": False}

    def update(self, record_id: str, content: str, *, kind: str = "") -> dict[str, Any]:
        """Replace an existing record's content (and optionally its kind)."""
        record_id = (record_id or "").strip()
        if not record_id:
            raise ValueError("update requires the id of the record to replace")
        current = self._metadata(record_id)
        if current is None:
            raise ValueError(f"no global memory record with id {record_id!r}")
        text = self._normalize_content(content)
        category = (kind or "").strip() or str(current.get("kind") or DEFAULT_KIND)
        metadata = {
            "kind": category,
            "ts": str(current.get("ts") or _stamp()),
            "updated_ts": _stamp(),
            "source_task_id": str(current.get("source_task_id") or ""),
            "source_run_id": str(current.get("source_run_id") or ""),
        }
        self._collection.update(ids=[record_id], documents=[text], metadatas=[metadata])
        LOGGER.info("global memory updated id=%s kind=%s chars=%d", record_id, category, len(text))
        return {"action": "update", "id": record_id, "kind": category, "updated": True}

    def forget(self, record_id: str) -> dict[str, Any]:
        """Delete one record by id."""
        record_id = (record_id or "").strip()
        if not record_id:
            raise ValueError("forget requires the id of the record to remove")
        if self._metadata(record_id) is None:
            raise ValueError(f"no global memory record with id {record_id!r}")
        self._collection.delete(ids=[record_id])
        LOGGER.info("global memory forgotten id=%s", record_id)
        return {"action": "forget", "id": record_id, "forgotten": True}

    def list_records(self, *, kind: str = "") -> list[dict[str, Any]]:
        """Return every stored record, newest-updated first, optionally filtered by kind."""
        found = self._collection.get(include=["documents", "metadatas"])
        ids = found.get("ids") or []
        documents = found.get("documents") or []
        metadatas = found.get("metadatas") or []
        wanted = (kind or "").strip()
        records: list[dict[str, Any]] = []
        for index, record_id in enumerate(ids):
            metadata = _metadata_at(metadatas, index)
            category = str(metadata.get("kind") or DEFAULT_KIND)
            if wanted and category != wanted:
                continue
            records.append(
                _record(
                    str(record_id),
                    category,
                    str(documents[index] if index < len(documents) else ""),
                    metadata,
                )
            )
        records.sort(
            key=lambda record: (record["updated_ts"] or record["ts"], record["id"]),
            reverse=True,
        )
        return records

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        """Return one record by id, or ``None`` when it does not exist."""
        record_id = (record_id or "").strip()
        if not record_id:
            return None
        found = self._collection.get(ids=[record_id], include=["documents", "metadatas"])
        ids = found.get("ids") or []
        if not ids:
            return None
        documents = found.get("documents") or []
        metadatas = found.get("metadatas") or []
        metadata = _metadata_at(metadatas, 0)
        return _record(
            str(ids[0]),
            str(metadata.get("kind") or DEFAULT_KIND),
            str(documents[0] if documents else ""),
            metadata,
        )

    def recall(
        self,
        query: str,
        *,
        k: int | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Return the records most semantically relevant to ``query``, bounded by chars."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        limit = self.recall_k if k is None else max(1, int(k))
        budget = self.recall_max_chars if max_chars is None else max(0, int(max_chars))
        total = int(self._collection.count())
        if total == 0:
            return {"action": "recall", "results": [], "count": 0, "truncated": False}

        result = self._collection.query(
            query_texts=[query],
            n_results=min(limit, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = _first(result.get("ids"))
        documents = _first(result.get("documents"))
        metadatas = _first(result.get("metadatas"))
        distances = _first(result.get("distances"))

        results: list[dict[str, Any]] = []
        used = 0
        truncated = False
        for index, record_id in enumerate(ids):
            content = str(documents[index] if index < len(documents) else "")
            metadata = metadatas[index] if index < len(metadatas) else {}
            kind = str((metadata or {}).get("kind") or DEFAULT_KIND)
            if budget:
                remaining = budget - used
                if remaining <= 0:
                    truncated = True
                    break
                if len(content) > remaining:
                    content = (
                        f"{content[: remaining - 1]}…" if remaining > 1 else "…"
                    )
                    truncated = True
            used += len(content)
            item: dict[str, Any] = {
                "id": str(record_id),
                "kind": kind,
                "content": content,
            }
            if index < len(distances) and distances[index] is not None:
                item["similarity"] = round(max(0.0, 1.0 - float(distances[index])), 4)
            results.append(item)

        LOGGER.info(
            "global memory recall query_chars=%d results=%d truncated=%s",
            len(query),
            len(results),
            truncated,
        )
        return {
            "action": "recall",
            "results": results,
            "count": len(results),
            "truncated": truncated,
        }

    # ---------------------------------------------------------------- private

    def _metadata(self, record_id: str) -> dict[str, Any] | None:
        found = self._collection.get(ids=[record_id], include=["metadatas"])
        ids = found.get("ids") or []
        if not ids:
            return None
        metadatas = found.get("metadatas") or []
        return dict(metadatas[0] or {}) if metadatas else {}

    def _nearest_duplicate(self, text: str) -> str:
        if int(self._collection.count()) == 0:
            return ""
        result = self._collection.query(
            query_texts=[text], n_results=1, include=["distances"]
        )
        ids = _first(result.get("ids"))
        distances = _first(result.get("distances"))
        if not ids or not distances or distances[0] is None:
            return ""
        similarity = 1.0 - float(distances[0])
        return str(ids[0]) if similarity >= self.dedupe_threshold else ""

    def _normalize_content(self, value: str) -> str:
        content = (value or "").strip()
        if not content:
            raise ValueError("content must not be empty")
        if len(content) > self.content_max_chars:
            original = len(content)
            marker = " … "
            room = max(0, self.content_max_chars - len(marker))
            head = room // 2
            tail = room - head
            content = f"{content[:head]}{marker}{content[-tail:]}" if tail else content[: self.content_max_chars]
            LOGGER.warning(
                "global memory content truncated from %d to %d chars", original, len(content)
            )
        return content


def _embedding_function(settings: Settings) -> Any:
    """Chroma embedding function selected by settings (``local`` needs no API key).

    ``local`` returns one ``ONNXMiniLM_L6_V2`` instance rather than Chroma's
    ``DefaultEmbeddingFunction``: the latter builds a fresh ONNX session on every call,
    which triples the latency of a single-text save or recall.
    """
    from chromadb.utils import embedding_functions

    choice = settings.llm_agent_global_memory_embedding_function
    model = settings.llm_agent_global_memory_embedding_model.strip()
    if choice == "openai":
        kwargs: dict[str, Any] = {
            "api_key": settings.api_key.get_secret_value(),
            "api_base": settings.api_base or settings.llm_host,
        }
        if model:
            kwargs["model_name"] = model
        return embedding_functions.OpenAIEmbeddingFunction(**kwargs)
    if choice == "ollama":
        kwargs = {"url": settings.llm_host}
        if model:
            kwargs["model_name"] = model
        return embedding_functions.OllamaEmbeddingFunction(**kwargs)
    if choice == "huggingface":
        kwargs = {}
        if model:
            kwargs["model_name"] = model
        return embedding_functions.HuggingFaceEmbeddingFunction(**kwargs)
    if model:
        LOGGER.debug(
            "ignoring llm_agent_global_memory_embedding_model=%r for the local embedding function",
            model,
        )
    return embedding_functions.ONNXMiniLM_L6_V2()


def _first(value: Any) -> list[Any]:
    """Chroma returns a per-query list of lists; a single query is the first inner list."""
    if not value:
        return []
    first = value[0]
    return list(first) if first else []


def _metadata_at(metadatas: Any, index: int) -> dict[str, Any]:
    """The metadata dict at ``index``, or an empty dict when Chroma returned none."""
    if not metadatas or index >= len(metadatas):
        return {}
    return dict(metadatas[index] or {})


def _record(
    record_id: str, kind: str, content: str, metadata: dict[str, Any]
) -> dict[str, Any]:
    """The public record shape shared by ``list_records`` and ``get_record``."""
    return {
        "id": record_id,
        "kind": kind,
        "content": content,
        "ts": str(metadata.get("ts") or ""),
        "updated_ts": str(metadata.get("updated_ts") or ""),
        "source_task_id": str(metadata.get("source_task_id") or ""),
        "source_run_id": str(metadata.get("source_run_id") or ""),
    }


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
