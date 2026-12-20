"""Load modality-specific dependencies when their subpackage is requested."""

from importlib import import_module

__all__ = ["image", "text"]


def __getattr__(name):
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
