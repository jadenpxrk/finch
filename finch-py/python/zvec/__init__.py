from __future__ import annotations

"""
Compatibility shim: allow `import zvec` to use Finch.

This is intentionally *not* a dependency on the upstream zvec project. It exists
so Finch can be used as a drop-in replacement for the zvec Python API surface
when desired.
"""

import sys
from types import ModuleType

import finch as _finch
import importlib


def _alias_module(alias: str, target: ModuleType) -> None:
    # Ensure `import zvec.*` resolves to Finch implementations.
    sys.modules.setdefault(alias, target)

def _try_import_and_alias(alias: str, finch_mod: str) -> None:
    try:
        mod = importlib.import_module(finch_mod)
    except Exception:  # pragma: no cover
        return
    _alias_module(alias, mod)


# Submodule aliases (zvec package layout → finch package layout)
_alias_module("zvec", sys.modules[__name__])
_alias_module("zvec.common", _finch.common)
_alias_module("zvec.executor", _finch.executor)
_alias_module("zvec.extension", _finch.extension)
_alias_module("zvec.model", _finch.model)
_alias_module("zvec.param", _finch.param)
_alias_module("zvec.schema", _finch.schema)
_alias_module("zvec.tool", _finch.tool)
_alias_module("zvec.typing", _finch.typing)

# zvec's lifecycle module is named `zvec.zvec`; Finch's is `finch.finch`.
_alias_module("zvec.zvec", _finch.finch)

# Upstream zvec's native module is `_zvec`. Finch provides a small pure-Python
# shim package at `_zvec` that re-exports Finch's native types.
_try_import_and_alias("zvec._zvec", "_zvec")

# Avoid duplicate-import class identity issues by aliasing common leaf modules.
_try_import_and_alias("zvec.common.constants", "finch.common.constants")

_try_import_and_alias("zvec.executor.query_executor", "finch.executor.query_executor")

_try_import_and_alias("zvec.tool.util", "finch.tool.util")

_try_import_and_alias("zvec.typing.enum", "finch.typing.enum")

_try_import_and_alias("zvec.extension.bm25_embedding_function", "finch.extension.bm25_embedding_function")
_try_import_and_alias("zvec.extension.embedding_function", "finch.extension.embedding_function")
_try_import_and_alias("zvec.extension.multi_vector_reranker", "finch.extension.multi_vector_reranker")
_try_import_and_alias("zvec.extension.openai_embedding_function", "finch.extension.openai_embedding_function")
_try_import_and_alias("zvec.extension.openai_function", "finch.extension.openai_function")
_try_import_and_alias("zvec.extension.qwen_embedding_function", "finch.extension.qwen_embedding_function")
_try_import_and_alias("zvec.extension.qwen_function", "finch.extension.qwen_function")
_try_import_and_alias("zvec.extension.qwen_rerank_function", "finch.extension.qwen_rerank_function")
_try_import_and_alias("zvec.extension.rerank_function", "finch.extension.rerank_function")
_try_import_and_alias("zvec.extension.sentence_transformer_embedding_function", "finch.extension.sentence_transformer_embedding_function")
_try_import_and_alias("zvec.extension.sentence_transformer_function", "finch.extension.sentence_transformer_function")
_try_import_and_alias("zvec.extension.sentence_transformer_rerank_function", "finch.extension.sentence_transformer_rerank_function")

_try_import_and_alias("zvec.model.collection", "finch.model.collection")
_try_import_and_alias("zvec.model.convert", "finch.model.convert")
_try_import_and_alias("zvec.model.doc", "finch.model.doc")
_try_import_and_alias("zvec.model.param", "finch.model.param")
_try_import_and_alias("zvec.model.param.vector_query", "finch.model.param.vector_query")
_try_import_and_alias("zvec.model.schema", "finch.model.schema")
_try_import_and_alias("zvec.model.schema.collection_schema", "finch.model.schema.collection_schema")
_try_import_and_alias("zvec.model.schema.field_schema", "finch.model.schema.field_schema")


# Re-export zvec-style public API from Finch.
from finch import (  # noqa: E402
    # lifecycle
    create_and_open,
    init,
    open,
    # core
    Collection,
    Doc,
    # schema
    CollectionSchema,
    CollectionStats,
    FieldSchema,
    VectorSchema,
    # params
    VectorQuery,
    InvertIndexParam,
    HnswIndexParam,
    FlatIndexParam,
    IVFIndexParam,
    CollectionOption,
    IndexOption,
    OptimizeOption,
    AddColumnOption,
    AlterColumnOption,
    HnswQueryParam,
    IVFQueryParam,
    # typing
    DataType,
    MetricType,
    QuantizeType,
    IndexType,
    LogLevel,
    LogType,
    Status,
    StatusCode,
    # tool
    require_module,
    # extensions
    DenseEmbeddingFunction,
    SparseEmbeddingFunction,
    QwenFunctionBase,
    OpenAIFunctionBase,
    SentenceTransformerFunctionBase,
    ReRanker,
    DefaultLocalDenseEmbedding,
    DefaultLocalSparseEmbedding,
    BM25EmbeddingFunction,
    OpenAIDenseEmbedding,
    QwenDenseEmbedding,
    QwenSparseEmbedding,
    RrfReRanker,
    WeightedReRanker,
    DefaultLocalReRanker,
    QwenReRanker,
)

__all__ = [
    # Zvec functions
    "create_and_open",
    "init",
    "open",
    # Core classes
    "Collection",
    "Doc",
    # Schema
    "CollectionSchema",
    "FieldSchema",
    "VectorSchema",
    "CollectionStats",
    # Parameters
    "VectorQuery",
    "InvertIndexParam",
    "HnswIndexParam",
    "FlatIndexParam",
    "IVFIndexParam",
    "CollectionOption",
    "IndexOption",
    "OptimizeOption",
    "AddColumnOption",
    "AlterColumnOption",
    "HnswQueryParam",
    "IVFQueryParam",
    # Extensions
    "DenseEmbeddingFunction",
    "SparseEmbeddingFunction",
    "QwenFunctionBase",
    "OpenAIFunctionBase",
    "SentenceTransformerFunctionBase",
    "ReRanker",
    "DefaultLocalDenseEmbedding",
    "DefaultLocalSparseEmbedding",
    "BM25EmbeddingFunction",
    "OpenAIDenseEmbedding",
    "QwenDenseEmbedding",
    "QwenSparseEmbedding",
    "RrfReRanker",
    "WeightedReRanker",
    "DefaultLocalReRanker",
    "QwenReRanker",
    # Typing
    "DataType",
    "MetricType",
    "QuantizeType",
    "IndexType",
    "LogLevel",
    "LogType",
    "Status",
    "StatusCode",
    # Tools
    "require_module",
]


# Version handling: prefer finch distribution metadata.
__version__: str
try:
    from importlib.metadata import version
except Exception:  # pragma: no cover
    version = None  # type: ignore[assignment]

try:
    __version__ = "unknown" if version is None else version("finch")
except Exception:  # pragma: no cover
    __version__ = "unknown"
