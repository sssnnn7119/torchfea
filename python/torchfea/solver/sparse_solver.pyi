import torch

class SparseSolver:
    """Native sparse factorization or iterative solver."""
    def __init__(self, matrix: torch.Tensor, backend: str = "auto") -> None: ...
    @classmethod
    def from_coo(
        cls,
        indices: torch.Tensor,
        values: torch.Tensor,
        size: int,
        backend: str = "auto",
    ) -> SparseSolver: ...
    @staticmethod
    def pardiso_diagnostic() -> str: ...
    def get_backend(self) -> str: ...
    def factorize(self) -> None: ...
    def solve(
        self,
        rhs: torch.Tensor,
        x0: torch.Tensor | None = None,
        tol: float = 0.001,
        max_iter: int = 1500,
    ) -> torch.Tensor: ...
