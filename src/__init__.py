"""Phase 4 preprocessor — public package interface.

Imports are lazy (PEP 562) so that ``python -m src.preprocessor`` does
not import the submodule twice (which emits a RuntimeWarning).
"""
from __future__ import annotations

__all__ = ["COLUMNS", "parse_file", "parse_text", "parse_bytes"]


def __getattr__(name):
    if name in __all__:
        from . import preprocessor
        return getattr(preprocessor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
