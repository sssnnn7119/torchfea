"""Configures the native logger and forwards Python-originated records to it."""

import logging
import os

from ._native import check, lib


class _NativeHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        """Forwards a formatted Python record to the same sinks as the native solver."""
        try:
            check(
                lib.torchfea_log_message(
                    record.levelno, record.name.encode(), self.format(record).encode()
                )
            )
        except Exception:
            self.handleError(record)


_logger = logging.getLogger("torchfea")
_handler = _NativeHandler()


def enable_logging(
    level: int = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
    file_log_level: int = logging.INFO,
) -> logging.Logger:
    """Configures stderr and optional append-only file logging for all TorchFEA models."""
    path = os.fsencode(log_file) if log_file else None
    check(lib.torchfea_enable_logging(level, path, file_log_level))
    _logger.setLevel(min(level, file_log_level) if path else level)
    _logger.addHandler(_handler)
    return _logger


def disable_logging() -> None:
    """Closes the native log file and stops TorchFEA output to its configured sinks."""
    lib.torchfea_disable_logging()
