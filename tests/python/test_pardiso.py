"""Exercise automatic backend selection in source and wheel installations."""

import os
import unittest

import torch

import torchfea as fe


class SparseSolverTest(unittest.TestCase):
    def test_direct_solve(self):
        solver = fe.SparseSolver.from_coo(
            torch.tensor([[0, 1], [0, 1]]),
            torch.tensor([2.0, 3.0], dtype=torch.float64),
            2,
        )
        solver.factorize()
        if os.environ.get("TORCHFEA_REQUIRE_PARDISO") == "1":
            self.assertEqual(
                solver.get_backend(), "pardiso", solver.pardiso_diagnostic()
            )
        solution = solver.solve(torch.tensor([2.0, 6.0], dtype=torch.float64))
        torch.testing.assert_close(
            solution, torch.tensor([1.0, 2.0], dtype=torch.float64)
        )


if __name__ == "__main__":
    unittest.main()
