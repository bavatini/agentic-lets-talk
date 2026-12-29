"""Backward-compatible module alias for src.rag.documents."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.rag.documents")
