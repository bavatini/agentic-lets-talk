"""Backward-compatible module alias for src.core.issue_logging."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.core.issue_logging")
