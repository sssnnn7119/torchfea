"""Check runtime discovery in pip, uv, user-site and Conda layouts without native builds."""
from importlib import metadata
from pathlib import Path, PurePosixPath
import os
import runpy
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


RUNTIME = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'python/torchfea/_runtime.py'))
GLOBALS = RUNTIME['prepare_runtime'].__globals__


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.m_temporary = tempfile.TemporaryDirectory(prefix='torchfea runtime ')
        self.addCleanup(self.m_temporary.cleanup)
        self.m_root = Path(self.m_temporary.name).resolve()
        self.m_torch = self.m_root / 'site-packages' / 'torch'
        (self.m_torch / 'lib').mkdir(parents=True)
        self.m_prefix = self.m_root / 'Python environment'
        self.m_metadata = types.SimpleNamespace(
            distribution=Mock(side_effect=metadata.PackageNotFoundError),
            PackageNotFoundError=metadata.PackageNotFoundError)
        self.m_platform = types.SimpleNamespace(platform='win32', prefix=str(self.m_prefix))
        self.m_environment = patch.dict(os.environ, {}, clear=True)
        self.m_environment.start()
        self.addCleanup(self.m_environment.stop)
        self.m_globals = patch.dict(GLOBALS, {
            'sys': self.m_platform,
            'sysconfig': types.SimpleNamespace(get_path=lambda p_name: str(self.m_prefix)),
            'site': types.SimpleNamespace(ENABLE_USER_SITE=False, getuserbase=lambda: str(self.m_root / 'user')),
            'metadata': self.m_metadata,
        })
        self.m_globals.start()
        self.addCleanup(self.m_globals.stop)

    def runtime(self, p_path):
        p_path.parent.mkdir(parents=True, exist_ok=True)
        p_path.touch()
        return p_path

    def test_pip_distribution_can_locate_runtime_outside_prefix(self):
        runtime = self.runtime(self.m_root / '用户 Library' / 'bin' / 'mkl_rt.2.dll')
        distribution = types.SimpleNamespace(files=[PurePosixPath('../../Library/bin/mkl_rt.2.dll')],
                                             locate_file=lambda p_entry: runtime)
        self.m_metadata.distribution = Mock(return_value=distribution)
        directories = RUNTIME['prepare_runtime'](self.m_torch)
        self.assertEqual(os.environ['PYPARDISO_MKL_RT'], str(runtime))
        self.assertIn(runtime.parent, directories)
        self.assertIn(self.m_torch / 'lib', directories)

    def test_uv_and_plain_python_need_no_conda_environment_variable(self):
        runtime = self.runtime(self.m_prefix / 'Library' / 'bin' / 'mkl_rt.3.dll')
        RUNTIME['prepare_runtime'](self.m_torch)
        self.assertEqual(os.environ['PYPARDISO_MKL_RT'], str(runtime))
        self.assertNotIn('CONDA_PREFIX', os.environ)
        self.assertNotIn('VIRTUAL_ENV', os.environ)

    def test_user_installation_data_directory_is_checked(self):
        site = types.SimpleNamespace(ENABLE_USER_SITE=True, getuserbase=lambda: str(self.m_root / 'user'))
        with patch.dict(GLOBALS, {'site': site}):
            runtime = self.runtime(self.m_root / 'user' / 'Library' / 'bin' / 'mkl_rt.dll')
            RUNTIME['prepare_runtime'](self.m_torch)
        self.assertEqual(os.environ['PYPARDISO_MKL_RT'], str(runtime))

    def test_linux_pip_versioned_runtime_is_found(self):
        self.m_platform.platform = 'linux'
        runtime = self.runtime(self.m_prefix / 'lib' / 'libmkl_rt.so.3')
        RUNTIME['prepare_runtime'](self.m_torch)
        self.assertEqual(os.environ['PYPARDISO_MKL_RT'], str(runtime))

    def test_explicit_invalid_runtime_is_preserved(self):
        self.runtime(self.m_prefix / 'Library' / 'bin' / 'mkl_rt.2.dll')
        explicit = str(self.m_root / 'missing' / 'mkl_rt.dll')
        os.environ['PYPARDISO_MKL_RT'] = explicit
        RUNTIME['prepare_runtime'](self.m_torch)
        self.assertEqual(os.environ['PYPARDISO_MKL_RT'], explicit)
        self.m_metadata.distribution.assert_not_called()

    def test_mac_does_not_probe_intel_mkl_packages(self):
        self.m_platform.platform = 'darwin'
        RUNTIME['prepare_runtime'](self.m_torch)
        self.assertNotIn('PYPARDISO_MKL_RT', os.environ)
        self.m_metadata.distribution.assert_not_called()


if __name__ == '__main__':
    unittest.main()
