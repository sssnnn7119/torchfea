from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from ..interfaces import Serializable

if TYPE_CHECKING:
    from .. import Assembly
    from .baseresult import BaseResult


class BaseSolver(Serializable):
    """
    Base class for all solvers in the FEA module.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "assembly",
        "_iter_now",
        "K_solver",
        "K_sp",
        "if_factorized",
        "__low_alpha_count",
    ]

    def __init__(self) -> None:
        """
        Initialize the FEA class.

        Args:
            nodes (torch.Tensor): The nodes of the finite element model.
        """

        self.assembly: Assembly = None
        """ The assembly of the finite element model. """

    def initialize(self, assembly: Assembly, *args: Any, **kwargs: Any) -> None:
        """
        Initialize the finite element model.

        Args:
            assembly: The assembly of the finite element model.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.
        """
        self.assembly = assembly

    def solve(
        self, GC0: torch.Tensor | None = None, *args: Any, **kwargs: Any
    ) -> BaseResult:
        """
        Solves the finite element analysis problem.

        Args:
            GC0: Initial generalized coordinates. Defaults to an empty tensor.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            The result of the finite element analysis. The result object should
            include convergence metadata (e.g. `converged`).
        """
