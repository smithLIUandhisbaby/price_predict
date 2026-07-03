"""
Log manager for the electricity price prediction system.

Provides:
- setup_logging(): Initialize log directory, handlers, and format
- get_logger(): Convenience to get a named logger
- Specialized loggers: train, predict, fallback, error

**Output policy** — scripts MUST NOT print anything to stdout/stderr
except the single final JSON result line.  All logging therefore goes
to rotating files under ``log/{suffix}/`` only; no console handlers are
attached to the root logger or to specialized loggers.  Real-time
monitoring is done by tailing the log files; the backend monitors the
process exit code + JSON result on stdout.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler

__all__ = [
    "setup_logging",
    "get_logger",
]

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_log_dir: str | None = None
_initialized: bool = False


def _default_log_dir() -> str:
    """Fallback log directory when setup_logging has not been called."""
    return os.path.join(os.getcwd(), "log", "base")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def setup_logging(
    log_dir: str,
    suffix: str = "base",
    level: int = logging.INFO,
    script_name: str = "app",
) -> None:
    """
    Initialize logging for the application.

    All logs are written to ``log/{suffix}/{script_name}_{date}.log``
    only.  No console output — the script's only stdout line is the
    final JSON result.

    Parameters
    ----------
    log_dir : str
        Absolute or relative path to the root ``log/`` directory.
    suffix : str
        Sub-directory name under ``log/`` (default ``"base"``).
    level : int
        Logging level for the file handler (default ``INFO``).
    script_name : str
        Stem of the per-script rotating log file (default ``"app"``).
    """
    global _log_dir, _initialized

    _log_dir = os.path.join(log_dir, suffix)
    os.makedirs(_log_dir, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove any previously attached handlers (idempotent).
    root_logger.handlers.clear()

    # --- File handler only — no console output ----------------------------
    today = datetime.now().strftime("%Y-%m-%d")
    filename = os.path.join(_log_dir, f"{script_name}_{today}.log")
    fh = TimedRotatingFileHandler(
        filename=filename,
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FMT))
    root_logger.addHandler(fh)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    If ``setup_logging`` has been called the root logger already has a
    rotating file handler attached, so child loggers propagate by default
    and need no extra configuration.
    """
    return logging.getLogger(name)
