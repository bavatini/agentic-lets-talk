"""Backward-compatible module alias for src.rag.observability."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.rag.observability")
