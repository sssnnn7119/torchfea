from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...io import legacy
from ...io.archive import read_record, write_record
from ..baseresult import BaseResult

if TYPE_CHECKING:
    from typing import Any


class DynamicResult(BaseResult):
    """
    The result of a dynamic finite element analysis (FEA) simulation.

    Attributes:
        GC_list: Saved generalized coordinates in time order.
        GV_list: Saved generalized velocities in time order.
        GA_list: Saved generalized accelerations in time order.
        time_list: Simulation times corresponding to the saved states.
        load_params: Named load parameter tensors saved with the result.
        total_time: Total elapsed time for the analysis.
        time_items: Elapsed times grouped by solver stage.
        model_hash: Fingerprint of the model definition used to produce the result.
    """

    GC_list: list[torch.Tensor]
    GV_list: list[torch.Tensor]
    GA_list: list[torch.Tensor]
    time_list: list[float]
    load_params: dict[str, torch.Tensor]
    time_items: dict[str, list[float]]
    total_time: float

    def __init__(
        self,
        GC_list: list[torch.Tensor],
        GV_list: list[torch.Tensor],
        GA_list: list[torch.Tensor],
        time_list: list[float],
        load_params: dict[str, torch.Tensor],
        total_time: float = 0.0,
        time_items: dict[str, list[float]] | None = None,
        model_hash: str | None = None,
    ) -> None:
        """
        Initialize Dynamic Result with the supplied configuration.

        Args:
            GC_list: Saved generalized coordinates in time order.
            GV_list: Saved generalized velocities in time order.
            GA_list: Saved generalized accelerations in time order.
            time_list: Simulation times corresponding to the saved states.
            load_params: Named load parameter tensors saved with the result.
            total_time: Total elapsed time for the analysis.
            time_items: Elapsed times grouped by solver stage.
            model_hash: Fingerprint of the model definition used to produce the
                result.
        """
        super().__init__()

        self.GC_list = [x.detach().to(device="cpu", copy=True) for x in GC_list]
        self.GV_list = [x.detach().to(device="cpu", copy=True) for x in GV_list]
        self.GA_list = [x.detach().to(device="cpu", copy=True) for x in GA_list]
        self.time_list = list(time_list)

        self.load_params = {
            k: v.detach().to(device="cpu", copy=True) for k, v in load_params.items()
        }

        self.total_time = float(total_time)
        self.time_items = time_items if time_items is not None else {}
        self.model_hash = model_hash

    def save(self, path: str) -> None:
        """
        Save.

        Args:
            path: Filesystem path to the input or output file.
        """
        if not self.model_hash:
            raise ValueError("Cannot save a result without a model hash.")
        fields: dict[str, Any] = {
            "kind": "dynamic",
            "GC_list": self.GC_list,
            "GV_list": self.GV_list,
            "GA_list": self.GA_list,
            "time_list": self.time_list,
            "load_params": self.load_params,
            "total_time": self.total_time,
            "time_items": self.time_items,
            "model_hash": self.model_hash,
        }
        write_record(path, fields)

    @classmethod
    def load(cls, path: str) -> DynamicResult:
        """
        Load.

        Args:
            path: Filesystem path to the input or output file.

        Returns:
            Load.
        """
        fields: dict[str, Any] | None = read_record(path, "dynamic")
        if fields is None:
            fields = legacy.result_fields(path, dynamic=True)
        return cls(
            GC_list=[torch.from_numpy(x) for x in fields["GC_list"]],
            GV_list=[torch.from_numpy(x) for x in fields["GV_list"]],
            GA_list=[torch.from_numpy(x) for x in fields["GA_list"]],
            time_list=fields["time_list"],
            load_params={
                k: torch.from_numpy(v) for k, v in fields["load_params"].items()
            },
            total_time=fields["total_time"],
            time_items=fields["time_items"],
            model_hash=fields["model_hash"],
        )
