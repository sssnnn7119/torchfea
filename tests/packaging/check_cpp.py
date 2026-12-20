"""Compile, link and run the public C++ API test against the installed wheel."""

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Build an independent CMake consumer using the wheel's exported target."""
    sdk = Path(distribution("torchfea").locate_file("torchfea")).resolve()
    source = Path(__file__).resolve().parents[1] / "cpp_api"
    torch = Path(distribution("torch").locate_file("torch"))
    libraries = (
        sdk,
        sdk.parent / "torchfea.libs",
        torch / "lib",
        torch.parent / "torch.libs",
    )
    env = os.environ.copy()
    search = {"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(
        sys.platform, "LD_LIBRARY_PATH"
    )
    paths = [str(path) for path in libraries if path.is_dir()]
    if env.get(search):
        paths.append(env[search])
    env[search] = os.pathsep.join(paths)

    with TemporaryDirectory() as build:
        subprocess.run(
            [
                "cmake",
                "-G",
                "Ninja",
                "-S",
                source,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DSDK_PREFIX={sdk.as_posix()}",
            ],
            check=True,
            env=env,
        )
        subprocess.run(["cmake", "--build", build], check=True, env=env)
        executable = "consumer.exe" if sys.platform == "win32" else "consumer"
        subprocess.run([Path(build) / executable], check=True, env=env)


if __name__ == "__main__":
    main()
