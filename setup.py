"""Package the ctypes facade and its CMake-built C API runtime."""

import runpy
from pathlib import Path

from setuptools import setup

build = runpy.run_path(str(Path(__file__).parent / "python" / "build_package.py"))
setup(
    distclass=build["BinaryDistribution"],
    cmdclass={"build_ext": build["CMakeBuildExt"], "bdist_wheel": build["CtypesWheel"]},
)
