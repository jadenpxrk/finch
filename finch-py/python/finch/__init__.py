"""
finch: Python bindings for the finch Rust vector database.
"""
from ._finch import (
    # Collection
    PyCollection as Collection,
    create_and_open,
    open,
    # Schema
    PyCollectionSchema as CollectionSchema,
    PyFieldSchema as FieldSchema,
    # Index params
    PyHnswIndexParam as HnswIndexParam,
    PyIvfIndexParam as IvfIndexParam,
    PyFlatIndexParam as FlatIndexParam,
    PyInvertIndexParam as InvertIndexParam,
    # Query
    PyVectorQuery as VectorQuery,
    PyQueryParam as QueryParam,
    PyCollectionOption as CollectionOption,
    # Doc
    PyDoc as Doc,
    # Types
    PyDataType as DataType,
    PyMetricType as MetricType,
    PyQuantizeType as QuantizeType,
)

# Compatibility aliases.
IVFIndexParam = IvfIndexParam

__all__ = [
    "Collection", "create_and_open", "open",
    "CollectionSchema", "FieldSchema",
    "IVFIndexParam",
    "HnswIndexParam", "IvfIndexParam", "FlatIndexParam", "InvertIndexParam",
    "VectorQuery", "QueryParam", "CollectionOption",
    "Doc",
    "DataType", "MetricType", "QuantizeType",
]
