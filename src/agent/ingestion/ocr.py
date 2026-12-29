"""Backward-compatible module alias for src.documents.ocr."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.documents.ocr")
