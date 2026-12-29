"""Backward-compatible module alias for src.guardrails.edge_cases."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.guardrails.edge_cases")
