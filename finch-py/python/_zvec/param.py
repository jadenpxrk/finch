"""
Compatibility shim for `_zvec.param`.

Upstream zvec's native module exposes a private `_VectorQuery` class used by the
Python query-executor layer for dtype conversions.

Finch exposes the equivalent native class from `finch._finch` and re-exports it
here so `from _zvec.param import _VectorQuery` continues to work.
"""

from __future__ import annotations

from finch import _finch as _native

_VectorQuery = _native._VectorQuery  # type: ignore[attr-defined]

__all__ = ["_VectorQuery"]

