"""
Finch-provided compatibility module for zvec.

This stub mirrors the public zvec Python API surface by re-exporting Finch's
implementations.
"""

from __future__ import annotations

from typing import Optional

from finch.extension import (
    BM25EmbeddingFunction,
    DefaultLocalDenseEmbedding,
    DefaultLocalReRanker,
    DefaultLocalSparseEmbedding,
    DenseEmbeddingFunction,
    OpenAIDenseEmbedding,
    OpenAIFunctionBase,
    QwenDenseEmbedding,
    QwenFunctionBase,
    QwenReRanker,
    QwenSparseEmbedding,
    ReRanker,
    RrfReRanker,
    SentenceTransformerFunctionBase,
    SparseEmbeddingFunction,
    WeightedReRanker,
)
from finch.model.collection import Collection
from finch.model.doc import Doc
from finch.model.param import (
    AddColumnOption,
    AlterColumnOption,
    CollectionOption,
    FlatIndexParam,
    HnswIndexParam,
    HnswQueryParam,
    IndexOption,
    InvertIndexParam,
    IVFIndexParam,
    IVFQueryParam,
    OptimizeOption,
)
from finch.model.param.vector_query import VectorQuery
from finch.model.schema import CollectionSchema, CollectionStats, FieldSchema, VectorSchema
from finch.tool import require_module
from finch.typing import (
    DataType,
    IndexType,
    MetricType,
    QuantizeType,
    Status,
    StatusCode,
)
from finch.typing.enum import LogLevel, LogType

__all__: list[str]
__version__: str


def init(
    *,
    log_type: Optional[LogType] = ...,
    log_level: Optional[LogLevel] = ...,
    log_dir: Optional[str] = ...,
    log_basename: Optional[str] = ...,
    log_file_size: Optional[int] = ...,
    log_overdue_days: Optional[int] = ...,
    query_threads: Optional[int] = ...,
    optimize_threads: Optional[int] = ...,
    invert_to_forward_scan_ratio: Optional[float] = ...,
    brute_force_by_keys_ratio: Optional[float] = ...,
    memory_limit_mb: Optional[int] = ...,
    wal_flush_every_docs: Optional[int] = ...,
    wal_fsync_every_docs: Optional[int] = ...,
) -> None: ...


def create_and_open(
    path: str,
    schema: CollectionSchema,
    option: Optional[CollectionOption] = ...,
) -> Collection: ...


def open(path: str, option: CollectionOption) -> Collection: ...
