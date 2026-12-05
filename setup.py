"""Build the same native library for the Python package and the standalone SDK."""

from importlib import metadata
import os
from pathlib import Path
import shlex
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.bdist_wheel import bdist_wheel


class NativeBuild(build_ext):
    def get_ext_filename(self, fullname):
        """Returns the platform library name relative to the package root."""
        name = {"win32": "torchfea.dll", "darwin": "libtorchfea.dylib"}.get(
            sys.platform, "libtorchfea.so"
        )
        return str(Path(*fullname.split(".")[:-1]) / name)

    def build_extension(self, ext):
        """Compiles the CPU kernel and stages the installed library in the wheel."""
        import torch

        root = Path(__file__).resolve().parent
        destination = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        build = Path(self.build_temp).resolve() / "native"
        stage = build / "stage"
        arguments = [
            "-DTORCHFEA_EXAMPLES=OFF",
            "-DBUILD_TESTING=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DTORCHFEA_TORCH_ROOT={Path(torch.__file__).resolve().parent}",
        ]
        try:
            mkl = metadata.distribution("mkl-devel")
        except metadata.PackageNotFoundError:
            pass  # Platforms using the Eigen backend do not need oneMKL.
        else:
            config = next(f for f in mkl.files if f.name == "MKLConfig.cmake")
            arguments.extend(
                [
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
        lib = next(stage.rglob(Path(self.get_ext_filename(ext.name)).name))
        destination.mkdir(parents=True, exist_ok=True)
        self.copy_file(str(lib), str(destination / lib.name))


class NativeWheel(bdist_wheel):
    def get_tag(self):
        """Returns the Python-independent platform tag for the ctypes ABI."""
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[Extension("torchfea._native", sources=[])],
    cmdclass={"build_ext": NativeBuild, "bdist_wheel": NativeWheel},
)
