"""Backward-compatible module alias for src.core.settings."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.core.settings")
