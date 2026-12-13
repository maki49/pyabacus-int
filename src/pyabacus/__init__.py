"""Python bindings for ABACUS numerical atomic orbital integrals."""

from importlib import import_module

__all__ = ["ModuleBase", "ModuleNAO", "ModuleGint", "Cell", "io"]


def __getattr__(name):
    if name == "Cell":
        from .cell import Cell

        return Cell
    # Keep the optional RI extension out of wildcard imports when RI is disabled.
    if name in __all__ or name == "ModuleRI":
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
