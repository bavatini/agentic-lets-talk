"""Backward-compatible module alias for src.documents.prompt_learner."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.documents.prompt_learner")
