"""Backward-compatible module alias for src.documents.sql_tool."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.documents.sql_tool")
