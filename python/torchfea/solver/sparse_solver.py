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

logger: logging.Logger = logging.getLogger(__name__)
Backend = Literal["auto", "pardiso", "scipy", "cg"]
_RHS = TypeVar("_RHS", torch.Tensor, np.ndarray)


class _Pardiso:
    """
    Adapts SciPy CSR buffers to the general nonsymmetric native factorization.

    Attributes:
        _factors: Native PARDISO factorization retained for repeated solves.
    """

    def factorize(self, matrix: csr_matrix) -> None:
        """
        Factorize the coefficient matrix for subsequent right-hand sides.

        Args:
            matrix: Coefficient matrix of the linear system.
        """
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        self._factors: Any = torch.classes.torchfea.PardisoLU(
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


@cache
def _pardiso_solver_class() -> type[_Pardiso] | None:
    """
    Pardiso solver class.

    Returns:
        Pardiso solver class.
    """
    try:
        _ = torch.classes.torchfea.PardisoLU
    except RuntimeError as error:
        logger.debug("PARDISO unavailable: %s", error)
        return None
    return _Pardiso


class SparseSolver:
    """
    Solve one fixed square sparse matrix for one or more right-hand sides.

    Direct backends factorize on demand. Auto mode prefers PARDISO for float64
    and falls back to SciPy SuperLU. The cg backend iterates on a PyTorch CSR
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
        self._cg_device: torch.device = (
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
        self.matrix: Any = matrix
        self._backend: Backend = backend
        self._lock: LockType = Lock()
        self._pardiso: _Pardiso | None = None
        self._release: finalize | None = None
        self._superlu: SuperLU | None = None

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
                self._factorize()

    def _factorize(self) -> None:
        """Compute and cache a sparse factorization using the configured backend."""
        if self._pardiso is not None or self._superlu is not None:
            return
        if self._backend != "scipy":
            factory: type[_Pardiso] | None = (
                _pardiso_solver_class() if self.matrix.dtype == np.float64 else None
            )
            if factory is not None:
                try:
                    self._pardiso = factory()
                    self._release = finalize(
                        self, self._pardiso.free_memory, everything=True
                    )
                    self._pardiso.factorize(self.matrix)
                    return
                except Exception as error:
                    logger.debug("PARDISO factorization failed", exc_info=True)
                    self._handle_pardiso_failure(error)
            elif self._backend == "pardiso":
                raise RuntimeError(
                    "PARDISO requires a working PyPardiso runtime and a float64 matrix"
                )
        from scipy.sparse.linalg import splu

        self._superlu = splu(self.matrix.tocsc())

    def _handle_pardiso_failure(self, error: Exception) -> None:
        """
        Handle pardiso failure.

        Args:
            error: Exception raised by the PARDISO backend.
        """
        if self._release is not None:
            try:
                self._release()
            except Exception as cleanup_error:
                logger.warning(
                    "PARDISO cleanup failed: %s", cleanup_error, exc_info=True
                )
        self._pardiso = None
        if self._backend == "pardiso":
            raise error
        logger.warning(
            "PARDISO failed, retrying this matrix with SciPy SuperLU: %s", error
        )
        self._backend = "scipy"

    def solve(
        self,
        rhs: _RHS,
        *,
        x0: torch.Tensor | np.ndarray | None = None,
        tol: float = 1e-3,
        max_iter: int = 1500,
    ) -> _RHS:
        """
        Solve a vector or columns of RHS. CG stops at squared relative residual <= tol.

        Args:
            rhs: Right-hand side of the linear system.
            x0: Initial guess for the iterative solve.
            tol: Convergence tolerance.
            max_iter: Upper limit on iterative solver steps.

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
                solution: np.ndarray = self._solve_array(array)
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
        if x0 is not None and x0.shape != rhs.shape:
            raise ValueError(
                "CG initial guess must have the same shape as the right-hand side"
            )
        if max_iter < 0 or tol < 0:
            raise ValueError("CG requires nonnegative max_iter and tol")
        device: Any = rhs.device if isinstance(rhs, torch.Tensor) else self._cg_device
        b: torch.Tensor = torch.as_tensor(rhs, device=device)
        dtype: torch.dtype = torch.promote_types(self.matrix.dtype, b.dtype)
        if not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.get_default_dtype()
        matrix: Any = self.matrix.to(device=device, dtype=dtype)
        b = b.to(dtype)
        x: torch.Tensor = (
            torch.zeros_like(b)
            if x0 is None
            else torch.as_tensor(x0, device=device, dtype=dtype).clone()
        )
        if b.ndim == 1:
            x = self._cg_vector(matrix, b, x, tol, max_iter)
        else:
            for col in range(b.shape[1]):
                x[:, col] = self._cg_vector(matrix, b[:, col], x[:, col], tol, max_iter)
        if isinstance(rhs, torch.Tensor):
            return (
                x.to(device="cpu", dtype=rhs.dtype)
                if rhs.is_floating_point() and x.is_floating_point()
                else x.cpu()
            )
        return x.cpu().numpy()

    @staticmethod
    def _cg_vector(
        matrix: torch.Tensor,
        b: torch.Tensor,
        x: torch.Tensor,
        tol: float,
        max_iter: int,
    ) -> torch.Tensor:
        """
        Cg vector.

        Args:
            matrix: Coefficient matrix of the linear system.
            b: Right-hand side in the linear system.
            x: Iterate or coordinates at which to evaluate the operation.
            tol: Convergence tolerance.
            max_iter: Upper limit on iterative solver steps.

        Returns:
            Cg vector.
        """
        return torch.ops.torchfea.conjugate_gradient(matrix, b, x, tol, max_iter)

    def _solve_array(self, rhs: np.ndarray) -> np.ndarray:
        """
        Solve array.

        Args:
            rhs: Right-hand side of the linear system.

        Returns:
            Solve array.
        """
        self._factorize()
        if self._pardiso is not None:
            try:
                result: np.ndarray = self._pardiso.solve(self.matrix, rhs)
                if not np.isfinite(result).all():
                    raise ArithmeticError("non-finite solution")
                return result
            except Exception as error:
                logger.debug("PARDISO solve failed", exc_info=True)
                self._handle_pardiso_failure(error)
                self._factorize()
        return self._superlu.solve(rhs)
