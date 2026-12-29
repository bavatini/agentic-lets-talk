"""Backward-compatible module alias for src.core.gateway."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.core.gateway")
