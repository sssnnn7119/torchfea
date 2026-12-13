from __future__ import annotations

import torch

from .._ffi import call


class SparseSolver:
    """Native sparse factorization or iterative solver."""

    def __init__(self, matrix: torch.Tensor, backend: str = "auto"):
        self._handle = call("create_SparseSolver", matrix, backend)

    @classmethod
    def from_coo(
        cls,
        indices: torch.Tensor,
        values: torch.Tensor,
        size: int,
        backend: str = "auto",
    ) -> SparseSolver:
        obj = cls.__new__(cls)
        obj._handle = call("SparseSolver_from_coo", indices, values, size, backend)
        return obj

    @staticmethod
    def pardiso_diagnostic() -> str:
        return call("SparseSolver_pardiso_diagnostic")

    def get_backend(self) -> str:
        return call("SparseSolver_get_backend", self._handle)

    def factorize(self) -> None:
        call("SparseSolver_factorize", self._handle)

    def solve(
        self,
        rhs: torch.Tensor,
        x0: torch.Tensor | None = None,
        tol: float = 1e-3,
        max_iter: int = 1500,
    ) -> torch.Tensor:
        return call("SparseSolver_solve", self._handle, rhs, x0, tol, max_iter)
