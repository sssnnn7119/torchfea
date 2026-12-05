"""Configures the native logger and forwards Python-originated records to it."""

from __future__ import annotations

import logging
import os

from ._native import check, lib


class _NativeHandler(logging.Handler):
    """Forward Python log records to the native logger."""

    def emit(self, record: logging.LogRecord) -> None:
        """
        Forwards a formatted Python record to the same sinks as the native solver.

        Args:
            record: Input or logging record being processed.
        """
        try:
            check(
                lib.torchfea_log_message(
                    record.levelno, record.name.encode(), self.format(record).encode()
                )
            )
        except Exception as error:
            # Match StreamHandler's recursion handling for user-provided formatters.
            if isinstance(error, RecursionError):
                raise
            self.handleError(record)


_logger: logging.Logger = logging.getLogger("torchfea")
_handler: _NativeHandler = _NativeHandler()


def enable_logging(
    level: int = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
    file_log_level: int = logging.INFO,
) -> logging.Logger:
    """
    Configures stderr and optional append-only file logging for all TorchFEA models.

    Args:
        level: Minimum severity accepted by the logger.
        log_file: Optional path for file logging.
        file_log_level: Minimum severity written to the log file.

    Returns:
        Enable logging.
    """
    path: bytes | None = os.fsencode(log_file) if log_file else None
    check(lib.torchfea_enable_logging(level, path, file_log_level))
    _logger.setLevel(min(level, file_log_level) if path else level)
    _logger.addHandler(_handler)
    return _logger


def disable_logging() -> None:
    """Closes the native log file and stops TorchFEA output to its configured sinks."""
    lib.torchfea_disable_logging()
