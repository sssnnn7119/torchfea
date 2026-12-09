"""Package the ctypes facade and its CMake-built C API runtime."""
from pathlib import Path
import runpy

from setuptools import setup

build = runpy.run_path(str(Path(__file__).parent / 'python' / 'build.py'))
setup(distclass=build['BinaryDistribution'],
      cmdclass={'build_py': build['CMakeBuildPy'], 'bdist_wheel': build['CtypesWheel']})
