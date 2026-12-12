import ctypes
import logging
import os

class Error(RuntimeError): ...

def load_library() -> ctypes.CDLL: ...
def enable_logging(
    level: int = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
    file_log_level: int = logging.INFO,
) -> None: ...
