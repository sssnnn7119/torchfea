"""Require real MKL PARDISO on supported x86_64 Python installations."""
import ctypes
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

    def test_pytorch_and_pardiso_threading_coexist_in_fresh_process(self):
        for layer in (None, 'SEQUENTIAL'):
            with self.subTest(layer=layer or 'default TBB'):
                environment = os.environ.copy()
                environment['KMP_DUPLICATE_LIB_OK'] = 'FALSE'
                environment['OMP_NUM_THREADS'] = '2'
                environment['MKL_NUM_THREADS'] = '2'
                environment.pop('MKL_THREADING_LAYER', None)
                if layer:
                    environment['MKL_THREADING_LAYER'] = layer
                subprocess.run([sys.executable, '-I', __file__, '--threading-runtime'],
                               env=environment, check=True)


def check_threading_runtime():
    """Initialize Torch's runtime first, then alternate dense work and fresh PARDISO factors."""
    torch.set_num_threads(2)
    dense = torch.full((256, 256), 0.5, dtype=torch.float64, requires_grad=True)
    torch.autograd.grad((dense @ dense).square().mean(), dense)
    size = 512
    diagonal = torch.arange(size)
    edges = torch.arange(size - 1)
    indices = torch.cat((torch.stack((diagonal, diagonal)),
                         torch.stack((edges, edges + 1)), torch.stack((edges + 1, edges))), dim=1)
    values = torch.cat((torch.full((size,), 4., dtype=torch.float64),
                        torch.full((2 * (size - 1),), -1., dtype=torch.float64)))
    expected = torch.ones(size, dtype=torch.float64)
    rhs = torch.full((size,), 2., dtype=torch.float64)
    rhs[0] = rhs[-1] = 3.
    for _ in range(40):
        factors = fe.SparseSolver.from_coo(indices, values, size, 'pardiso')
        factors.factorize()
        assert factors.backend == 'pardiso', fe.SparseSolver.pardiso_diagnostic()
        assert torch.allclose(factors.solve(rhs), expected)
        gradient, = torch.autograd.grad((dense @ dense).square().mean(), dense)
        assert torch.isfinite(gradient).all()
    layer = os.environ.get('MKL_THREADING_LAYER') or 'TBB'
    diagnostic = fe.SparseSolver.pardiso_diagnostic()
    assert f'threading={layer}' in diagnostic, diagnostic
    # Query MKL itself: a diagnostic label alone cannot distinguish TBB (4) from GNU (3).
    runtime = ctypes.CDLL(os.environ['PYPARDISO_MKL_RT'])
    get_layer = runtime.MKL_Set_Threading_Layer
    get_layer.argtypes = [ctypes.c_int]
    get_layer.restype = ctypes.c_int
    actual = get_layer(-1)  # Invalid selection queries the current layer without changing it.
    assert actual == {'TBB': 4, 'SEQUENTIAL': 1}[layer], (actual, diagnostic)
    assert os.environ.get('KMP_DUPLICATE_LIB_OK') == 'FALSE'


if __name__ == '__main__':
    if '--threading-runtime' in sys.argv:
        check_threading_runtime()
    elif '--missing-runtime' in sys.argv:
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
