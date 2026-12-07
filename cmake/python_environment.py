"""Report build dependencies from the selected Python environment as JSON."""

from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path


def main() -> None:
    """Print Torch, its Linux ABI, and the optional oneMKL CMake directory."""
    environment = {
        "prefix": Path(sys.prefix).as_posix(),
        "torch_root": "",
        "torch_abi": "",
        "torch_error": "",
        "mkl_dir": "",
    }
    try:
        import torch
    except Exception as error:
        environment["torch_error"] = str(error)
    else:
        environment["torch_root"] = Path(torch.__file__).resolve().parent.as_posix()
        environment["torch_abi"] = str(
            int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))
        )

    try:
        mkl = metadata.distribution("mkl-devel")
    except metadata.PackageNotFoundError:
        pass
    else:
        for entry in mkl.files or ():
            if entry.name == "MKLConfig.cmake":
                environment["mkl_dir"] = mkl.locate_file(entry).resolve().parent.as_posix()
                break
    print(json.dumps(environment))


if __name__ == "__main__":
    main()
