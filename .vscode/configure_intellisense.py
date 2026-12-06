"""Generate the C++ compilation database using the selected Python environment."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path


def main() -> int:
    """Configure the IntelliSense build with the active interpreter's PyTorch."""
    torch_spec = find_spec("torch")
    if torch_spec is None or torch_spec.origin is None:
        sys.exit(
            f"PyTorch is not installed in the selected Python environment ({sys.executable})."
        )

    root = Path(__file__).resolve().parents[1]
    torch_root = Path(torch_spec.origin).resolve().parent
    return subprocess.run(
        [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(root / "build" / "vscode"),
            # Resolve the libraries again if the VS Code interpreter changed.
            "-Utorch_cpu",
            "-Uc10",
            f"-DTORCHFEA_TORCH_ROOT={torch_root}",
            f"-DCMAKE_PREFIX_PATH={sys.prefix}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DTORCHFEA_VIEWER=OFF",
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
