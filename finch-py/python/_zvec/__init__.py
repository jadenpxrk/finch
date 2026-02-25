"""
Finch-provided private compatibility module for upstream zvec internals.

Upstream zvec exposes a native module named `_zvec` with submodules like
`_zvec.param`. Some of zvec's own tests (and some downstream code) import these
private modules directly.

Finch does not depend on upstream zvec, but it provides this shim so that
`import _zvec` and `import _zvec.param` can work when Finch is used as a drop-in
replacement.
"""

from __future__ import annotations

from finch import _finch as _native

# Re-export common private classes used by upstream tests.
_Doc = _native._Doc  # type: ignore[attr-defined]


def __getattr__(name: str):
    return getattr(_native, name)

