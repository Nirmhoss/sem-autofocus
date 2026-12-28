"""Public interface of the frozen SEM autofocus controller."""

# Configure vendored imports before loading the numerical export.
from . import paths as paths
from .controller import Controller

__all__ = ["Controller"]
