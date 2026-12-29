"""Backward-compatible gateway package exports."""

from src.core.gateway import AIGateway, parse_json_object
from src.guardrails.input_guard import guard_input

__all__ = ["AIGateway", "guard_input", "parse_json_object"]
