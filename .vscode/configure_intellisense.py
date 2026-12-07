"""Share the selected Python with CMake and configure the common build directory."""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Write a Python selection cache, optionally running CMake afterwards."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-python", action="store_true")
    parser.add_argument("--build-directory", type=Path, default=root / "build")
    arguments = parser.parse_args()
    build = arguments.build_directory.resolve()
    build.mkdir(parents=True, exist_ok=True)
    selection = build / "vscode-python.cmake"
    selection.write_text(
        "# Generated from VS Code's selected Python.\n"
        f"set(Python3_EXECUTABLE [==[{Path(sys.executable).as_posix()}]==] "
        'CACHE FILEPATH "Python selected in VS Code" FORCE)\n',
        encoding="utf-8",
    )
    if arguments.select_python:
        return 0
    return subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(build),
            "-C",
            str(selection),
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
