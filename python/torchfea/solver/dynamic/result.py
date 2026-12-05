from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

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

        self.GC_list: list[torch.Tensor] = [
            x.detach().to(device="cpu", copy=True) for x in GC_list
        ]
        self.GV_list: list[torch.Tensor] = [
            x.detach().to(device="cpu", copy=True) for x in GV_list
        ]
        self.GA_list: list[torch.Tensor] = [
            x.detach().to(device="cpu", copy=True) for x in GA_list
        ]
        self.time_list: list[float] = list(time_list)

        self.load_params: dict[str, torch.Tensor] = {
            k: v.detach().to(device="cpu", copy=True) for k, v in load_params.items()
        }

        self.total_time: float = float(total_time)
        self.time_items: dict[str, list[float]] = (
            time_items if time_items is not None else {}
        )
        self.model_hash: str | None = model_hash

    def save(self, path: str) -> None:
        """
        Save.

        Args:
            path: Filesystem path to the input or output file.
        """
        if not self.model_hash:
            raise ValueError("Cannot save a result without a model hash.")
        save_dict: dict[str, Any] = {
            "GC_list": [x.cpu().numpy() for x in self.GC_list],
            "GV_list": [x.cpu().numpy() for x in self.GV_list],
            "GA_list": [x.cpu().numpy() for x in self.GA_list],
            "time_list": np.array(self.time_list),
            "load_params": {k: v.cpu().numpy() for k, v in self.load_params.items()},
            "total_time": self.total_time,
            "time_items": self.time_items,
            "model_hash": self.model_hash,
        }
        np.savez_compressed(path, **save_dict)

    @classmethod
    def load(cls, path: str) -> "DynamicResult":
        """
        Load.

        Args:
            path: Filesystem path to the input or output file.

        Returns:
            Load.
        """
        with np.load(path, allow_pickle=True) as data:
            load_params_np: Any = data["load_params"].item()
            load_params: dict[Any, torch.Tensor] = {
                k: torch.as_tensor(v, device="cpu") for k, v in load_params_np.items()
            }
            model_hash: str = str(np.asarray(data["model_hash"]).reshape(-1)[0])
            return cls(
                GC_list=[torch.from_numpy(x) for x in data["GC_list"]],
                GV_list=[torch.from_numpy(x) for x in data["GV_list"]],
                GA_list=[torch.from_numpy(x) for x in data["GA_list"]],
                time_list=data["time_list"].tolist(),
                load_params=load_params,
                total_time=float(data["total_time"]),
                time_items=data["time_items"].item(),
                model_hash=model_hash,
            )
