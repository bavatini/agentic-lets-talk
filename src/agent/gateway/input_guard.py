"""Backward-compatible module alias for src.guardrails.input_guard."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.guardrails.input_guard")
