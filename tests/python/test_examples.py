"""Compare the kernel, C, C++ facade and ctypes examples on the same small model."""
from pathlib import Path
import csv
import math
import os
import re
import subprocess
import sys
import tempfile

import torch
import torchfea as fe


def main():
    """Run all four entry points and compare their saved states and coordinate sensitivities."""
    kernel, c_api, cpp, python_script, fixture = [str(Path(value).resolve()) for value in sys.argv[1:]]
    commands = [[kernel], [c_api], [cpp], [sys.executable, python_script]]
    fe.set_default_dtype(torch.float64)
    fe.set_num_threads(1)
    runtime_paths = [str(Path(fe.load_library()._name).resolve().parent),
                     str(Path(torch.__file__).resolve().parent / 'lib')]
    # Loading the Python facade may discover MKL and set PYPARDISO_MKL_RT.
    # The native examples need that same environment for backend-identical comparisons.
    environment = dict(os.environ, OMP_NUM_THREADS='1')
    environment['PATH'] = os.pathsep.join(filter(None, (*runtime_paths, environment.get('PATH'))))
    with tempfile.TemporaryDirectory(prefix='torchfea-examples-') as temporary:
        directory = Path(temporary)
        expected = None
        for index, command in enumerate(commands):
            result_path = directory / f'result-{index}.npz'
            csv_path = directory / f'sensitivity-{index}.csv'
            completed = subprocess.run(command + [fixture, str(result_path), str(csv_path), 'cpu'],
                                       env=environment, text=True, capture_output=True, timeout=120)
            if completed.returncode:
                raise RuntimeError(f'Example {command} exited with {completed.returncode}.\n'
                                   f'stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}')
            assert 'Converged: yes' in completed.stdout
            assert re.search(r'\bstep\s+backend\b', completed.stdout), completed.stdout
            if command[0] == sys.executable:
                assert 'TorchFEA native library:' in completed.stdout, completed.stdout
                backend = re.search(r'Last Newton linear solver backend: (\S+)', completed.stdout)
                assert backend and backend[1] in ('pardiso', 'sparselu'), completed.stdout
            rotation = float(re.search(r'Head reference-point rotation about y: (\S+) rad', completed.stdout)[1])
            with csv_path.open(newline='') as source:
                reader = csv.DictReader(source)
                assert reader.fieldnames == ['part', 'node_index', 'x', 'y', 'z', 'dRy_dx', 'dRy_dy', 'dRy_dz']
                rows = list(reader)
            assert len(rows) == 6
            result = fe.StaticResult.load(str(result_path))
            if expected is None:
                expected = rotation, rows, result
                continue
            assert math.isclose(rotation, expected[0], rel_tol=1e-10, abs_tol=1e-14)
            assert result.model_hash == expected[2].model_hash
            assert torch.allclose(result.gc, expected[2].gc, rtol=1e-12, atol=1e-14)
            for actual, reference in zip(rows, expected[1]):
                for key in actual:
                    if key in ('part', 'node_index'):
                        assert actual[key] == reference[key]
                    else:
                        assert math.isclose(float(actual[key]), float(reference[key]), rel_tol=1e-10, abs_tol=1e-14)
        print('All four examples agree on rotation, saved displacement, model hash and all 18 coordinate derivatives.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
