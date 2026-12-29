"""Backward-compatible module alias for src.rag.pipeline."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.rag.pipeline")
