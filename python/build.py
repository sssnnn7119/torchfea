"""Setuptools adapter building the C API runtime shipped with the pure ctypes facade."""
from pathlib import Path
import os
import shlex
import subprocess
import sys

from setuptools import Distribution
from setuptools.command.build_ext import build_ext
from wheel.bdist_wheel import bdist_wheel


class BinaryDistribution(Distribution):
    """Mark the wheel as platform-specific because it ships the native C API library."""
    def has_ext_modules(self):
        return True


class CMakeBuildExt(build_ext):
    """Build the ctypes runtime in the wheel or source package for editable installs."""
    def _runtime_path(self, p_inplace=False):
        if p_inplace:
            package = Path(self.get_finalized_command('build_py').get_package_dir('torchfea'))
        else:
            package = Path(self.build_lib) / 'torchfea'
        name = {'win32': 'torchfea.dll', 'darwin': 'libtorchfea.1.dylib'}.get(
            sys.platform, 'libtorchfea.so.1')
        return (package / name).resolve()

    def run(self):
        source = Path(__file__).resolve().parents[1]
        runtime = self._runtime_path(self.editable_mode or self.inplace)
        output = runtime.parent
        binary = Path(os.environ.get('TORCHFEA_BUILD_DIRECTORY') or
                      Path(self.build_temp) / 'ctypes-runtime').resolve()
        arguments = [
            'cmake', '-S', str(source), '-B', str(binary), '-DCMAKE_BUILD_TYPE=Release',
            f'-DPython3_EXECUTABLE={sys.executable}',
            f'-DTORCHFEA_PYTHON_OUTPUT_DIRECTORY={output}',
            '-DTORCHFEA_BUILD_CAPI=ON', '-DTORCHFEA_BUILD_CPP=OFF',
            '-DTORCHFEA_BUILD_PYTHON=ON', '-DTORCHFEA_BUILD_EXAMPLES=OFF', '-DBUILD_TESTING=OFF',
        ]
        arguments.extend(shlex.split(os.environ.get('CMAKE_ARGS', '')))
        subprocess.run(arguments, check=True)
        environment = os.environ.copy()
        environment.setdefault('CMAKE_BUILD_PARALLEL_LEVEL', '2')
        subprocess.run(['cmake', '--build', str(binary), '--config', 'Release',
                        '--target', 'torchfea_python'], env=environment, check=True)
        if not runtime.is_file():
            raise RuntimeError(f'The CMake build did not produce the C API library: {runtime}')

    def get_outputs(self):
        return [str(self._runtime_path())]

    def get_output_mapping(self):
        if self.editable_mode or self.inplace:
            return {str(self._runtime_path()): str(self._runtime_path(True))}
        return {}


class CtypesWheel(bdist_wheel):
    """The runtime is architecture-specific and independent of the CPython extension ABI."""
    def get_tag(self):
        _, _, platform = super().get_tag()
        return 'py3', 'none', platform
