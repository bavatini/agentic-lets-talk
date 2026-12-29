"""Shared, privacy-conscious runtime issue logging."""

import logging
import threading
from pathlib import Path

ISSUE_LOG_PATH = Path(__file__).resolve().parents[2] / "issue.log"
_LOGGER_NAME = "lets_talk.issues"
_handler_lock = threading.Lock()


def _ensure_logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    with _handler_lock:
        if not logger.handlers:
            handler = logging.FileHandler(ISSUE_LOG_PATH, encoding="utf-8")
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s [%(process)d] %(message)s")
            )
            logger.addHandler(handler)
            logger.setLevel(logging.ERROR)
            logger.propagate = False
    return logger


class _IssueLoggerProxy:
    """Delegates to the shared logger, re-attaching a handler if cleared or re-pathed."""

    def error(self, msg, *args, **kwargs):
        _ensure_logger().error(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        _ensure_logger().warning(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        _ensure_logger().info(msg, *args, **kwargs)

    def debug(self, msg, *args, **kwargs):
        _ensure_logger().debug(msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        _ensure_logger().exception(msg, *args, **kwargs)

    @property
    def handlers(self):
        return logging.getLogger(_LOGGER_NAME).handlers


def get_issue_logger():
    _ensure_logger()
    return _IssueLoggerProxy()
