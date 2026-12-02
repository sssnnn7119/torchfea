"""Previous memory-optimized flow, retained to reproduce sparse-contact regressions.

The formulas and derivative kernel are inherited; only the previous screening
batch limit and repeated per-batch energy geometry are restored.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from torchfea.model.loads.contact import (
    Contact, ContactSelf, ContactBase, _pair_values, _surface_values,
)


class _PreviousFlow(ContactBase):
    @property
    def _value_batch_size(self) -> int:
        return self._batch_size

    def _energy_values(self, y1: torch.Tensor, y2: torch.Tensor, pairs: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        elements1, inverse1 = torch.unique(pairs[0], return_inverse=True)
        elements2, inverse2 = torch.unique(pairs[1], return_inverse=True)
        value = _pair_values(
            _surface_values(self.surface_element1, y1, elements1),
            _surface_values(self.surface_element2, y2, elements2), pairs,
            self.surface_element1, self.surface_element2, parameters,
            torch.stack((inverse1, inverse2)),
        )
        return -value.penalty.sum()

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        y1, y2 = self._configuration(RGC)
        energy = (y1.sum() + y2.sum() + self._parameters.sum()) * 0
        use_checkpoint = self._requires_graph(y1, y2)
        for pairs in self._point_pairs.split(self._batch_size, dim=1):
            if use_checkpoint:
                energy = energy + checkpoint(self._energy_values, y1, y2, pairs, self._parameters, use_reentrant=False)
            else:
                energy = energy + self._energy_values(y1, y2, pairs, self._parameters)
        return energy


class PreviousContact(_PreviousFlow, Contact):
    pass


class PreviousContactSelf(_PreviousFlow, ContactSelf):
    pass
