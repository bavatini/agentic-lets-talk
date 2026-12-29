"""Backward-compatible module alias for src.rag.engine."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.rag.engine")
