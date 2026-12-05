"""Atomic publication of native archives with additional Python definition records."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def staged_archive(destination):
    """Replaces the destination once every native and Python NPZ entry is complete."""
    destination = Path(destination)
    with NamedTemporaryFile(
        dir=destination.parent, suffix=".npz", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
