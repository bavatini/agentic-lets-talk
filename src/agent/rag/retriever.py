"""Backward-compatible module alias for src.rag.retriever."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.rag.retriever")
