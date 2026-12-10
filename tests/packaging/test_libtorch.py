"""Configure tiny fixtures to check wheel discovery without a CUDA compiler or SDK."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CMAKE = shutil.which('cmake')


@unittest.skipUnless(CMAKE, 'LibTorch discovery tests require CMake')
class LibTorchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='torchfea torch ')
        self.addCleanup(temporary.cleanup)
        self.m_root = Path(temporary.name).resolve()
        self.m_torch = self.m_root / 'packages/torch'
        (self.m_torch / 'lib').mkdir(parents=True)
        (self.m_torch / 'include/torch/csrc/api/include').mkdir(parents=True)
        (self.m_torch / '__init__.py').write_text(
            'from types import SimpleNamespace\nversion = SimpleNamespace(debug=False)\n'
            'def compiled_with_cxx11_abi(): return True\n', encoding='utf-8')
        modules = self.m_root / 'modules'
        modules.mkdir()
        (modules / 'FindPython3.cmake').write_text(
            f'set(Python3_EXECUTABLE [==[{Path(sys.executable).as_posix()}]==])\n'
            'set(Python3_Interpreter_FOUND TRUE)\n', encoding='utf-8')
        config = self.m_torch / 'share/cmake/Torch'
        config.mkdir(parents=True)
        (config / 'TorchConfig.cmake').write_text(
            'if(FIXTURE_CUDA)\n'
            '  message(FATAL_ERROR "CUDA wheel must not load TorchConfig or enable CUDA")\n'
            'endif()\n'
            'add_library(torch INTERFACE IMPORTED)\n'
            'set(Torch_FOUND TRUE)\n'
            'file(WRITE "${CMAKE_BINARY_DIR}/used-config.txt" "yes")\n', encoding='utf-8')

    def configure(self, p_system, p_cuda, p_build_type='Release', p_missing=None):
        names = ['torch', 'torch_cpu', 'c10'] + (['torch_cuda', 'c10_cuda'] if p_cuda else [])
        for name in names:
            files = [f'{name}.dll', f'{name}.lib'] if p_system == 'Windows' else [f'lib{name}.so']
            for filename in files:
                if filename != p_missing:
                    (self.m_torch / 'lib' / filename).touch()
        # The target platform is simulated; LANGUAGES NONE never invokes a host compiler.
        (self.m_root / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.20)\n'
            'project(TorchDiscovery NONE)\n'
            f'set(CMAKE_SYSTEM_NAME {p_system})\n'
            f'set(MSVC {"TRUE" if p_system == "Windows" else "FALSE"})\n'
            'list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/modules")\n'
            f'include([==[{(ROOT / "cmake/find_libtorch.cmake").as_posix()}]==])\n'
            'get_property(languages GLOBAL PROPERTY ENABLED_LANGUAGES)\n'
            'if("CUDA" IN_LIST languages)\n'
            '  message(FATAL_ERROR "CUDA language must not be enabled")\n'
            'endif()\n'
            'foreach(property IN ITEMS IMPORTED_LOCATION IMPORTED_IMPLIB '
            'INTERFACE_LINK_LIBRARIES INTERFACE_LINK_OPTIONS INTERFACE_COMPILE_DEFINITIONS)\n'
            '  get_target_property(value torch ${property})\n'
            '  file(WRITE "${CMAKE_BINARY_DIR}/${property}.txt" "${value}")\n'
            'endforeach()\n', encoding='utf-8')
        environment = os.environ.copy()
        for name in ('Torch_DIR', 'CMAKE_PREFIX_PATH', 'TORCH_INSTALL_PREFIX', 'CMAKE_TOOLCHAIN_FILE'):
            environment.pop(name, None)
        environment['PYTHONPATH'] = str(self.m_root / 'packages')
        return subprocess.run([CMAKE, '-S', str(self.m_root), '-B', str(self.m_root / 'build'),
                               f'-DCMAKE_BUILD_TYPE={p_build_type}',
                               f'-DFIXTURE_CUDA={"ON" if p_cuda else "OFF"}',
                               '-DCMAKE_CUDA_COMPILER=missing-nvcc'],
                              env=environment, capture_output=True, text=True)

    def property(self, p_name):
        return (self.m_root / 'build' / f'{p_name}.txt').read_text(encoding='utf-8')

    def test_windows_cuda_uses_dll_import_libraries_and_retains_cuda_registration(self):
        for _ in range(2):
            result = self.configure('Windows', True, 'RelWithDebInfo')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.property('IMPORTED_LOCATION').endswith('/torch.dll'))
        self.assertTrue(self.property('IMPORTED_IMPLIB').endswith('/torch.lib'))
        libraries = self.property('INTERFACE_LINK_LIBRARIES')
        for name in ('torch_cpu', 'c10', 'torch_cuda', 'c10_cuda'):
            self.assertIn(f'/{name}.lib', libraries)
        self.assertIn('/INCLUDE:?warp_size@cuda@at@@YAHXZ', self.property('INTERFACE_LINK_OPTIONS'))
        self.assertNotIn('--no-as-needed', libraries)
        self.assertFalse((self.m_root / 'build/used-config.txt').exists())

    def test_linux_cuda_preserves_abi_and_backend_registration(self):
        result = self.configure('Linux', True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.property('IMPORTED_LOCATION').endswith('/libtorch.so'))
        self.assertIn('_GLIBCXX_USE_CXX11_ABI=1', self.property('INTERFACE_COMPILE_DEFINITIONS'))
        self.assertIn('--no-as-needed', self.property('INTERFACE_LINK_LIBRARIES'))

    def test_windows_cpu_uses_standard_torch_config(self):
        result = self.configure('Windows', False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.m_root / 'build/used-config.txt').exists())

    def test_macos_cpu_uses_standard_torch_config(self):
        result = self.configure('Darwin', False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.m_root / 'build/used-config.txt').exists())

    def test_windows_release_wheel_rejects_debug_with_actionable_message(self):
        result = self.configure('Windows', True, 'Debug')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('RelWithDebInfo or Release', ' '.join(result.stderr.split()))
        self.assertNotIn('CUDA compiler identification', result.stderr)

    def test_missing_windows_cuda_import_library_is_reported(self):
        result = self.configure('Windows', True, p_missing='c10_cuda.lib')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing c10_cuda.lib', ' '.join(result.stderr.split()))


if __name__ == '__main__':
    unittest.main()
