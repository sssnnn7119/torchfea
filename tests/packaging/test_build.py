"""Check native build destinations and editable mappings without invoking CMake."""
from pathlib import Path
import os
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


BUILD = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'python/build.py'))


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.m_temporary = tempfile.TemporaryDirectory(prefix='torchfea packaging ')
        self.addCleanup(self.m_temporary.cleanup)
        self.m_root = Path(self.m_temporary.name).resolve()
        self.m_package = self.m_root / 'source' / 'torchfea'
        self.m_package.mkdir(parents=True)
        distribution = BUILD['BinaryDistribution']({
            'packages': ['torchfea'],
            'package_dir': {'torchfea': str(self.m_package)},
            'cmdclass': {'build_ext': BUILD['CMakeBuildExt']},
        })
        self.m_command = distribution.get_command_obj('build_ext')
        self.m_command.ensure_finalized()
        self.m_command.build_lib = str(self.m_root / 'build_lib')
        self.m_command.build_temp = str(self.m_root / 'build_temp')
        self.m_library = {'win32': 'torchfea.dll', 'darwin': 'libtorchfea.1.dylib'}.get(
            sys.platform, 'libtorchfea.so.1')

    def run_build(self, p_editable, p_directory=None):
        self.m_command.editable_mode = p_editable
        output = None
        binary = None

        def cmake(p_arguments, **p_options):
            nonlocal output, binary
            self.assertTrue(p_options['check'])
            if '--build' not in p_arguments:
                binary = Path(p_arguments[p_arguments.index('-B') + 1])
                argument = next(value for value in p_arguments
                                if value.startswith('-DTORCHFEA_PYTHON_OUTPUT_DIRECTORY='))
                output = Path(argument.split('=', 1)[1])
            else:
                self.assertEqual(Path(p_arguments[p_arguments.index('--build') + 1]), binary)
                output.mkdir(parents=True, exist_ok=True)
                (output / self.m_library).write_bytes(b'native build fixture')

        with patch.dict(os.environ, {'CMAKE_ARGS': '', 'TORCHFEA_BUILD_DIRECTORY': str(p_directory or '')}), patch.dict(
                BUILD['CMakeBuildExt'].run.__globals__, {'subprocess': types.SimpleNamespace(run=cmake)}):
            self.m_command.run()
        self.assertEqual(binary, (p_directory or self.m_root / 'build_temp' / 'ctypes-runtime').resolve())
        return output

    def test_wheel_library_is_built_inside_build_lib(self):
        output = self.run_build(False)
        self.assertEqual(output, self.m_root / 'build_lib' / 'torchfea')
        self.assertEqual(self.m_command.get_outputs(), [str(output / self.m_library)])
        self.assertEqual(self.m_command.get_output_mapping(), {})

    def test_editable_library_and_mapping_are_in_place(self):
        self.m_command.editable_mode = True
        staged = self.m_root / 'build_lib' / 'torchfea' / self.m_library
        self.assertEqual(self.m_command.get_output_mapping(), {str(staged): str(self.m_package / self.m_library)})
        self.assertEqual(self.run_build(True), self.m_package)
        self.assertTrue((self.m_package / self.m_library).is_file())

    def test_existing_build_directory_is_used_for_configure_and_build(self):
        self.assertEqual(self.run_build(True, self.m_root / 'existing native build'), self.m_package)

    def test_native_build_failure_is_not_ignored(self):
        failure = subprocess.CalledProcessError(1, ['cmake'])
        with patch.dict(BUILD['CMakeBuildExt'].run.__globals__,
                        {'subprocess': types.SimpleNamespace(run=Mock(side_effect=failure))}):
            with self.assertRaises(subprocess.CalledProcessError):
                self.m_command.run()

    def test_missing_library_fails_the_build(self):
        with patch.dict(BUILD['CMakeBuildExt'].run.__globals__,
                        {'subprocess': types.SimpleNamespace(run=Mock())}):
            with self.assertRaisesRegex(RuntimeError, 'C API library'):
                self.m_command.run()


if __name__ == '__main__':
    unittest.main()
