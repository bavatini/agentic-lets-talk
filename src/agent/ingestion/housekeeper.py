"""Backward-compatible module alias for src.housekeeper.service."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.housekeeper.service")
