from __future__ import annotations

import os
from typing import ClassVar, Optional

from ..common.constants import TEXT
from ..tool import require_module


class OpenAIFunctionBase:
    _MODEL_DIMENSIONS: ClassVar[dict[str, int]] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self._model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        if not self._api_key:
            raise ValueError(
                "OpenAI API key is required. Provide api_key= or set OPENAI_API_KEY."
            )

    @property
    def model(self) -> str:
        return self._model

    def _get_client(self):
        openai = require_module("openai")
        if self._base_url:
            return openai.OpenAI(api_key=self._api_key, base_url=self._base_url)
        return openai.OpenAI(api_key=self._api_key)

    def _call_text_embedding_api(self, input: TEXT, dimension: Optional[int] = None) -> list:
        client = self._get_client()
        params = {"model": self.model, "input": input}
        if dimension is not None:
            params["dimensions"] = dimension
        try:
            resp = client.embeddings.create(**params)
        except Exception as e:
            raise RuntimeError(f"Failed to call OpenAI API: {e!s}") from e

        data = getattr(resp, "data", None)
        if not data:
            raise ValueError("Invalid OpenAI response: missing data")
        embedding = getattr(data[0], "embedding", None)
        if not isinstance(embedding, list):
            raise ValueError("Invalid OpenAI response: embedding is not a list")
        return embedding

