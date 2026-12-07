"""Build the same native library for the Python package and the standalone SDK."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

if TYPE_CHECKING:
    from importlib.metadata import Distribution, PackagePath


class NativeBuild(build_ext):
    """Build and stage the CMake extension during package installation."""

    def get_ext_filename(self, fullname: str) -> str:
        """
        Returns the platform library name relative to the package root.

        Args:
            fullname: Fully qualified Python extension module name.

        Returns:
            Platform library name relative to the package root.
        """
        name: str = {"win32": "torchfea.dll", "darwin": "libtorchfea.dylib"}.get(
            sys.platform, "libtorchfea.so"
        )
        return str(Path(*fullname.split(".")[:-1]) / name)

    def build_extension(self, ext: Extension) -> None:
        """
        Compiles the CPU kernel and stages the installed library in the wheel.

        Args:
            ext: Extension definition being built.
        """
        import torch

        root: Path = Path(__file__).resolve().parent
        destination: Path = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        build: Path = Path(self.build_temp).resolve() / "native"
        stage: Path = build / "stage"
        arguments: list[str] = [
            "-DTORCHFEA_EXAMPLES=OFF",
            "-DBUILD_TESTING=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DEIGEN_INCLUDE_DIR={root / 'thirdparty' / 'eigen'}",
            f"-DTORCHFEA_TORCH_ROOT={Path(torch.__file__).resolve().parent}",
        ]
        try:
            mkl: Distribution = metadata.distribution("mkl-devel")
        except metadata.PackageNotFoundError:
            pass  # Platforms using the Eigen backend do not need oneMKL.
        else:
            config: PackagePath = next(
                f for f in mkl.files if f.name == "MKLConfig.cmake"
            )
            arguments.extend(
                [
                    "-UMKL_*",
                    "-Umkl_*_file",
                    f"-DMKL_DIR={mkl.locate_file(config).resolve().parent}",
                    "-DMKL_LINK=sdl",
                ]
            )
        subprocess.run(
            [
                "cmake",
                "-S",
                str(root),
                "-B",
                str(build),
                *arguments,
                *shlex.split(os.environ.get("CMAKE_ARGS", "")),
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build), "--config", "Release"], check=True
        )
        # Install first so the wheel does not inherit the build machine's RPATH.
        subprocess.run(
            [
                "cmake",
                "--install",
                str(build),
                "--config",
                "Release",
                "--prefix",
                str(stage),
            ],
            check=True,
        )
        lib: Path = next(stage.rglob(Path(self.get_ext_filename(ext.name)).name))
        destination.mkdir(parents=True, exist_ok=True)
        self.copy_file(str(lib), str(destination / lib.name))


class NativeWheel(bdist_wheel):
    """Package the compiled native library in a platform-specific wheel."""

    def get_tag(self) -> tuple[str, str, str]:
        """
        Returns the platform tag for the ctypes package.

        Returns:
            Python 3, no Python extension ABI, and the native library platform.
        """
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[
        Extension("torchfea._native", sources=[]),
    ],
    cmdclass={"build_ext": NativeBuild, "bdist_wheel": NativeWheel},
)
