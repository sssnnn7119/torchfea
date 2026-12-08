"""Sparse direct and conjugate-gradient solves for finite-element matrices."""

from __future__ import annotations

import logging
from _thread import LockType
from functools import cache
from threading import Lock
from typing import Any, Literal, Self, TypeVar
from weakref import finalize

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import SuperLU

from torchfea import _native

logger: logging.Logger = logging.getLogger(__name__)
Backend = Literal["auto", "pardiso", "scipy", "cg"]
_RHS = TypeVar("_RHS", torch.Tensor, np.ndarray)


class _Pardiso:
    """
    Adapts SciPy CSR buffers to the general nonsymmetric native factorization.

    Attributes:
        _factors: Native PARDISO factorization retained for repeated solves.
    """

    _factors: Any

    def factorize(self, matrix: csr_matrix) -> None:
        """
        Factorize the coefficient matrix for subsequent right-hand sides.

        Args:
            matrix: Coefficient matrix of the linear system.
        """
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        self._factors = _native.PardisoLU(
            torch.from_numpy(matrix.indptr),
            torch.from_numpy(matrix.indices),
            torch.from_numpy(matrix.data),
        )

    def solve(self, matrix: csr_matrix, rhs: np.ndarray) -> np.ndarray:
        """
        Solve.

        Args:
            matrix: Coefficient matrix of the linear system.
            rhs: Right-hand side of the linear system.

        Returns:
            Solution in the ordering of the right-hand side.
        """
        return self._factors.solve(torch.from_numpy(np.asarray(rhs))).numpy()

    def free_memory(self, everything: bool = True) -> None:
        """
        Free memory.

        Args:
            everything: Whether to release all factorization storage.
        """
        self._factors = None


class _EigenLU:
    """Adapt the reference sparse containers to portable native Eigen SparseLU."""

    def __init__(self, matrix: csr_matrix) -> None:
        """Factor canonical CSR arrays through the native Eigen frontend."""
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        self._factors = _native.EigenSparseLU(
            torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices), torch.from_numpy(matrix.data)
        )

    def solve(self, rhs: np.ndarray, trans: str = "N") -> np.ndarray:
        """Solve ordinary or transposed right-hand sides using the saved native factors."""
        operation = self._factors.solve_transposed if trans == "T" else self._factors.solve
        return operation(torch.from_numpy(np.ascontiguousarray(rhs))).numpy()


@cache
def _pardiso_solver_class() -> type[_Pardiso] | None:
    """
    Pardiso solver class.

    Returns:
        Pardiso solver class.
    """
    return _Pardiso if _native.lib.torchfea_pardiso_lu_available() else None


class SparseSolver:
    """
    Solve one fixed square sparse matrix for one or more right-hand sides.

    Direct backends factorize on demand. Auto mode prefers PARDISO for float64
    and falls back to native Eigen SparseLU for real matrices. The cg backend iterates on a PyTorch CSR
    matrix and is intended for symmetric positive-definite systems.

    Attributes:
        _cg_device: Device used for conjugate-gradient matrix-vector products.
        matrix: Coefficient matrix of the linear system.
        _backend: Sparse linear algebra backend used by this solver.
        _lock: Lock protecting access to reusable solver state.
        _pardiso: PARDISO solver retaining the factorization.
        _release: Finalizer that releases the native factorization.
        _superlu: SciPy sparse LU factorization.
    """

    _cg_device: torch.device
    _lock: LockType
    _pardiso: _Pardiso | None
    _release: finalize | None
    _superlu: SuperLU | _EigenLU | None
    _backend: Backend
    matrix: Any

    def __init__(
        self, matrix: sp.spmatrix | torch.Tensor, *, backend: Backend = "auto"
    ) -> None:
        """
        Initialize Sparse Solver with the supplied configuration.

        Args:
            matrix: Coefficient matrix of the linear system.
            backend: Linear algebra backend used for the sparse solve.
        """
        if backend not in ("auto", "pardiso", "scipy", "cg"):
            raise ValueError(f"Unknown sparse solver backend: {backend!r}")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("SparseSolver requires a square matrix")
        self._cg_device = (
            matrix.device if isinstance(matrix, torch.Tensor) else torch.device("cpu")
        )
        if isinstance(matrix, torch.Tensor):
            if matrix.layout not in (torch.sparse_coo, torch.sparse_csr):
                raise ValueError("Expected a sparse COO or CSR tensor")
            matrix = matrix.detach().cpu().to_sparse_csr()
            if backend != "cg":
                matrix = sp.csr_matrix(
                    (
                        matrix.values().numpy(),
                        matrix.col_indices().numpy(),
                        matrix.crow_indices().numpy(),
                    ),
                    shape=matrix.shape,
                )
        else:
            matrix = matrix.tocsr()
            if backend == "cg":
                # PyTorch CSR requires sorted, distinct columns in each row.
                if not matrix.has_canonical_format:
                    matrix = matrix.copy()
                    matrix.sum_duplicates()
                matrix = torch.sparse_csr_tensor(
                    matrix.indptr,
                    matrix.indices,
                    matrix.data,
                    size=matrix.shape,
                    device="cpu",
                    check_invariants=True,
                )
        self.matrix = matrix
        self._backend = backend
        self._lock = Lock()
        self._pardiso = None
        self._release = None
        self._superlu = None

    @classmethod
    def from_coo(
        cls,
        indices: torch.Tensor,
        values: torch.Tensor,
        size: int,
        *,
        backend: Backend = "auto",
    ) -> Self:
        """
        Assemble a square matrix from PyTorch COO entries, summing duplicates.

        Args:
            indices: Zero-based indices into the corresponding field.
            values: Values in the order required by the receiving object.
            size: Number of entries in the requested field.
            backend: Linear algebra backend used for the sparse solve.

        Returns:
            An instance of this class with the requested state.
        """
        if backend == "cg":
            matrix: torch.Tensor | csr_matrix = torch.sparse_coo_tensor(
                indices,
                values.detach(),
                (size, size),
                device=values.device,
                check_invariants=True,
            )
        else:
            rows: Any
            cols: Any
            rows, cols = indices.detach().cpu().numpy()
            matrix = sp.csr_matrix(
                (values.detach().cpu().numpy(), (rows, cols)), shape=(size, size)
            )
        return cls(matrix, backend=backend)

    def factorize(self) -> None:
        """Prepare direct factors. CG uses its assembled CSR matrix as-is."""
        if self._backend != "cg":
            with self._lock:
                _factorize_sparse(self)

    def solve(
        self,
        rhs: _RHS,
        *,
        x0: torch.Tensor | np.ndarray | None = None,
        tol: float = 1e-3,
        max_iter: int = 1500,
        transpose: bool = False,
    ) -> _RHS:
        """
        Solve a vector or columns of RHS. CG stops at squared relative residual <= tol.

        Args:
            rhs: Right-hand side of the linear system.
            x0: Initial guess for the iterative solve.
            tol: Convergence tolerance.
            max_iter: Upper limit on iterative solver steps.
            transpose: Solve the transposed system with the retained factors.

        Returns:
            Solution in the ordering of the right-hand side.
        """
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.matrix.shape[0]:
            raise ValueError("Right-hand side dimensions do not match the matrix")
        if self._backend == "cg":
            return self._solve_cg(rhs, x0, tol, max_iter)
        array: np.ndarray = (
            rhs.detach().cpu().numpy() if isinstance(rhs, torch.Tensor) else rhs
        )
        if array.size:
            with self._lock:
                solution: np.ndarray = _solve_sparse_array(self, array, transpose)
        else:
            solution = np.empty(array.shape, dtype=self.matrix.dtype)
        if isinstance(rhs, torch.Tensor):
            result: torch.Tensor = torch.from_numpy(solution)
            if result.is_floating_point() and rhs.is_floating_point():
                return result.to(rhs.dtype)
            return result
        return solution

    @torch.no_grad()
    def _solve_cg(
        self, rhs: _RHS, x0: torch.Tensor | np.ndarray | None, tol: float, max_iter: int
    ) -> _RHS:
        """
        Solve the sparse linear system by conjugate gradients.

        Args:
            rhs: Right-hand side of the linear system.
            x0: Initial guess for the iterative solve.
            tol: Convergence tolerance.
            max_iter: Upper limit on iterative solver steps.

        Returns:
            Solution in the ordering of the right-hand side.
        """
        tensor_rhs: bool = isinstance(rhs, torch.Tensor)
        solution: torch.Tensor = _native.solve_cg(
            self.matrix,
            torch.as_tensor(rhs),
            None if x0 is None else torch.as_tensor(x0),
            rhs.device if tensor_rhs else self._cg_device,
            tol,
            max_iter,
            tensor_rhs,
        )
        return solution if tensor_rhs else solution.numpy()


def _fallback(solver: Any, error: Exception) -> None:
    """Release failed factors and select the configured fallback backend.

    Args:
        solver: Sparse or static solver that owns this operation.
        error: Failure from the preferred sparse backend.
    """

    if solver._release is not None:
        try:
            solver._release()
        except Exception as cleanup:  # noqa: BLE001 - preserve the original factorization failure.
            logger.warning("PARDISO cleanup failed: %s", cleanup)
    solver._pardiso = None
    if solver._backend == "pardiso":
        raise error
    logger.warning("PARDISO failed, retrying this matrix with Eigen SparseLU: %s", error)
    solver._backend = "scipy"


def _factorize_sparse(solver: SparseSolver, /) -> None:
    """Factorize through the configured direct backend.

    Args:
        solver: Sparse or static solver that owns this operation.
    """
    if solver._pardiso is not None or solver._superlu is not None:
        return
    if solver._backend != "scipy":
        factory = _pardiso_solver_class() if solver.matrix.dtype == np.float64 else None
        if factory:
            try:
                solver._pardiso = factory()
                solver._release = finalize(
                    solver, solver._pardiso.free_memory, everything=True
                )
                solver._pardiso.factorize(solver.matrix)
                return
            except Exception as error:  # noqa: BLE001 - backend failures use the configured fallback.
                _fallback(solver, error)
        elif solver._backend == "pardiso":
            raise RuntimeError(
                "PARDISO requires a working runtime and a float64 matrix"
            )
    if np.issubdtype(solver.matrix.dtype, np.floating):
        solver._superlu = _EigenLU(solver.matrix)
    else:
        from scipy.sparse.linalg import splu
        solver._superlu = splu(solver.matrix.tocsc())


def _solve_sparse_array(solver: SparseSolver, rhs: np.ndarray, transpose: bool, /) -> np.ndarray:
    """Solve using cached direct factors.

    Args:
        solver: Sparse or static solver that owns this operation.
        rhs: Right-hand side vector or matrix.
        transpose: Solve the transposed system when true.

    Returns:
        Solution in the same right-hand-side column order.
    """
    _factorize_sparse(solver)
    if transpose:
        if solver._pardiso is not None:
            return solver._pardiso._factors.solve_transposed(torch.from_numpy(np.ascontiguousarray(rhs))).numpy()
        return solver._superlu.solve(rhs, trans="T")
    if solver._pardiso:
        try:
            result = solver._pardiso.solve(solver.matrix, rhs)
            if not np.isfinite(result).all():
                raise ArithmeticError("non-finite solution")
            return result
        except Exception as error:  # noqa: BLE001 - backend failures use the configured fallback.
            _fallback(solver, error)
            _factorize_sparse(solver)
    return solver._superlu.solve(rhs)
