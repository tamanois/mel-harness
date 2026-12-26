"""Shared Chroma embedding-function selection for the local stores.

Both durable stores (global memory and the skills library) build their embeddings
from Chroma's embedding functions, selected by the
``llm_agent_global_memory_embedding_*`` settings. ``local`` (the default) uses the
bundled all-MiniLM-L6-v2 ONNX model on CPU with no API call; the first use downloads
the model once. One builder here, so a new embedding backend is one edit, not two.
This module never imports litellm.
"""

from __future__ import annotations

import logging
from typing import Any

from core.config import Settings

LOGGER = logging.getLogger(__name__)


def embedding_function(settings: Settings) -> Any:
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