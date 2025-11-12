"""
Enhanced logging configuration for the RAG system.

Provides structured logging with context, file rotation, and different log levels.
"""

import logging
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from logging.handlers import RotatingFileHandler


class StructuredFormatter(logging.Formatter):
    """Custom formatter that outputs structured JSON logs."""

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON.

        Args:
            record: Log record to format

        Returns:
            JSON-formatted log string
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add custom fields from extra
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        return json.dumps(log_data)


class ContextLogger:
    """
    Logger wrapper that adds contextual information to log messages.

    This logger makes it easy to add structured context to logs without
    modifying every log call.
    """

    def __init__(self, name: str, context: Optional[Dict[str, Any]] = None):
        """
        Initialize the context logger.

        Args:
            name: Logger name (usually __name__)
            context: Additional context to include in all logs
        """
        self.logger = logging.getLogger(name)
        self.context = context or {}

    def _log(self, level: int, message: str, **kwargs):
        """
        Internal log method that adds context.

        Args:
            level: Log level
            message: Log message
            **kwargs: Additional context fields
        """
        extra_fields = {**self.context, **kwargs}
        extra = {"extra_fields": extra_fields} if extra_fields else {}
        self.logger.log(level, message, extra=extra)

    def debug(self, message: str, **kwargs):
        """Log debug message with context."""
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs):
        """Log info message with context."""
        self._log(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs):
        """Log warning message with context."""
        self._log(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs):
        """Log error message with context."""
        self._log(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs):
        """Log critical message with context."""
        self._log(logging.CRITICAL, message, **kwargs)

    def add_context(self, **kwargs):
        """
        Add persistent context to this logger.

        Args:
            **kwargs: Context fields to add
        """
        self.context.update(kwargs)

    def remove_context(self, *keys):
        """
        Remove context fields.

        Args:
            *keys: Context keys to remove
        """
        for key in keys:
            self.context.pop(key, None)


def setup_logging(
    log_level: str = "INFO",
    log_dir: Optional[str] = "logs",
    log_to_file: bool = True,
    log_to_console: bool = True,
    structured: bool = False,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Setup logging configuration for the application.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files (None to disable file logging)
        log_to_file: Whether to log to file
        log_to_console: Whether to log to console
        structured: Use JSON structured logging
        max_bytes: Maximum size of log file before rotation
        backup_count: Number of backup files to keep

    Returns:
        Configured root logger

    Example:
        >>> logger = setup_logging(log_level="DEBUG", structured=True)
        >>> logger.info("Application started")
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Choose formatter
    if structured:
        formatter = StructuredFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # File handler with rotation
    if log_to_file and log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(exist_ok=True)

        log_file = log_path / "rag_system.log"
        file_handler = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        # Separate error log
        error_file = log_path / "errors.log"
        error_handler = RotatingFileHandler(
            error_file, maxBytes=max_bytes, backupCount=backup_count
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        root_logger.addHandler(error_handler)

    return root_logger


def get_logger(name: str, context: Optional[Dict[str, Any]] = None) -> ContextLogger:
    """
    Get a context-aware logger.

    Args:
        name: Logger name (usually __name__)
        context: Additional context to include in logs

    Returns:
        ContextLogger instance

    Example:
        >>> logger = get_logger(__name__, context={"user_id": "123"})
        >>> logger.info("User action", action="login")
    """
    return ContextLogger(name, context)
