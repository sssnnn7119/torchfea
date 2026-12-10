"""Require real MKL PARDISO on supported x86_64 Python installations."""
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest

import torch
import torchfea as fe


SUPPORTED = sys.platform in ('win32', 'linux') and platform.machine().lower() in ('amd64', 'x86_64')


def solver(backend='auto', dtype=torch.float64):
    return fe.SparseSolver.from_coo(
        torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.int64),
        torch.tensor([4., 2., 1., 3.], dtype=dtype), 2, backend)


@unittest.skipUnless(SUPPORTED, 'MKL runtime wheels are used on Windows/Linux x86_64 only')
class PardisoTests(unittest.TestCase):
    def test_automatic_and_explicit_pardiso_vector_and_multiple_rhs(self):
        for backend in ('auto', 'pardiso'):
            with self.subTest(backend=backend):
                factors = solver(backend)
                factors.factorize()
                self.assertEqual(factors.backend, 'pardiso', fe.SparseSolver.pardiso_diagnostic())
                rhs = torch.tensor([[4., 6.], [1., 4.]], dtype=torch.float64)
                expected = torch.tensor([[1., 1.], [0., 1.]], dtype=torch.float64)
                self.assertTrue(torch.allclose(factors.solve(rhs), expected))
                self.assertTrue(torch.allclose(factors.solve(rhs[:, 0]), expected[:, 0]))

    def test_float32_fallback_is_visible_and_explicit_pardiso_reports_dtype(self):
        factors = solver(dtype=torch.float32)
        factors.factorize()
        self.assertEqual(factors.backend, 'sparselu')
        with self.assertRaisesRegex(fe.Error, 'float64'):
            solver('pardiso', torch.float32).factorize()

    def test_explicit_missing_library_still_falls_back_or_reports_failure(self):
        if os.environ.get('TORCHFEA_TEST_MISSING_MKL'):
            return
        environment = os.environ.copy()
        environment['PYPARDISO_MKL_RT'] = str(Path(__file__).resolve().parent / 'missing-mkl-runtime')
        environment['TORCHFEA_TEST_MISSING_MKL'] = '1'
        subprocess.run([sys.executable, '-I', __file__, '--missing-runtime'], env=environment, check=True)


if __name__ == '__main__':
    if '--missing-runtime' in sys.argv:
        factors = solver()
        factors.factorize()
        assert factors.backend == 'sparselu', factors.backend
        try:
            solver('pardiso').factorize()
        except fe.Error as error:
            assert 'missing-mkl-runtime' in str(error), error
        else:
            raise AssertionError('An explicitly missing MKL runtime was silently accepted')
    else:
        unittest.main()
