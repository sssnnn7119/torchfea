"""Atomic publication of native archives with additional Python definition records."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def staged_archive(destination: str | PathLike[str]) -> Iterator[Path]:
    """
    Replaces the destination once every native and Python NPZ entry is complete.

    Args:
        destination: Final path of the archive.

    Yields:
        Staged archive.
    """
    destination = Path(destination)
    with NamedTemporaryFile(
        dir=destination.parent, suffix=".npz", delete=False
    ) as stream:
        temporary: Path = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
