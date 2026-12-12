"""Locate optional native runtimes in the active Python installation."""

import os
import site
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

_MKL_NAMES = {
    "win32": ("mkl_rt.dll", "mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.1.dll"),
    "linux": ("libmkl_rt.so", "libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so.1"),
}


def _mkl_runtime(p_torch_directory):
    """Find MKL's SDL without importing PyPardiso or searching other environments."""
    names = _MKL_NAMES.get(sys.platform, ())
    if not names:
        return None
    # Distribution records also cover pip --user and custom installation schemes.
    try:
        distribution = metadata.distribution("mkl")
    except metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        candidates = {}
        for entry in distribution.files or ():
            if entry.name in names:
                path = Path(distribution.locate_file(entry)).resolve()
                if path.is_file():
                    candidates[entry.name] = path
        for name in names:
            if name in candidates:
                return candidates[name]
    prefixes = [Path(sys.prefix), Path(sysconfig.get_path("data"))]
    if site.ENABLE_USER_SITE:
        prefixes.append(Path(site.getuserbase()))
    directories = [Path(p_torch_directory) / "lib"]
    for prefix in dict.fromkeys(prefixes):
        directories.extend((prefix / "Library" / "bin", prefix / "lib", prefix / "bin"))
    for directory in directories:
        for name in names:
            path = directory / name
            if path.is_file():
                return path.resolve()
    return None


def prepare_runtime(p_torch_directory):
    """Select active-environment MKL and return native dependency directories.

    An explicit PYPARDISO_MKL_RT remains authoritative, including an invalid
    path supplied to require a diagnostic instead of silently selecting MKL.
    """
    explicit = os.environ.get("PYPARDISO_MKL_RT")
    runtime = (
        Path(explicit).expanduser() if explicit else _mkl_runtime(p_torch_directory)
    )
    if runtime is not None and runtime.is_file():
        runtime = runtime.resolve()
        if not explicit:
            os.environ["PYPARDISO_MKL_RT"] = str(runtime)
    directories = [Path(p_torch_directory).resolve() / "lib"]
    if runtime is not None and runtime.is_absolute():
        directories.append(runtime.parent)
    return tuple(
        dict.fromkeys(directory for directory in directories if directory.is_dir())
    )
