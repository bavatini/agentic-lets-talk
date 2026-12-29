"""Backward-compatible module alias for src.guardrails.policy_learning."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.guardrails.policy_learning")
