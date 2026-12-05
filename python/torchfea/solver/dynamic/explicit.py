"""Explicit time integration of the assembled system."""

from time import perf_counter

import torch

from ..basesolver import BaseSolver
from .result import DynamicResult


class DynamicExplicitSolver(BaseSolver):
    def __init__(self, time_end=1.0, time_per_storage=1e-4):
        super().__init__()
        self._time_end = time_end
        self._time_per_storage = time_per_storage
        self._next_storage_time = 0.0
        self._deltaT = 0.0

    def estimate_critical_timestep(self, safety_factor=0.8):
        return safety_factor * 5.0e-6

    def initialize(self, assembly):
        super().initialize(assembly)
        assembly.initialize_dynamic()
        self._deltaT = self.estimate_critical_timestep()
        print(f"Estimated critical timestep: {self._deltaT:.4e} s", flush=True)
        if self._deltaT <= 0:
            raise ValueError("Critical timestep must be positive.")
        print(f"Critical timestep estimated: {self._deltaT:.4e} s", flush=True)
        self._GC_list, self._GV_list, self._GA_list, self._time_list = [], [], [], []

    def get_lumped_mass_inv(self, GC):
        indices, values = self.assembly.assemble_mass_matrix(GC)
        return torch.ops.torchfea.inverse_lumped_mass(GC, indices, values)

    def solve(self, GC0=None, GV0=None, *args, **kwargs):
        started = perf_counter()
        if GC0 is None:
            GC0 = self.assembly._GC
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        inverse = self.get_lumped_mass_inv(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            positions, velocities, accelerations, times = (
                torch.ops.torchfea.explicit_dynamics(
                    model,
                    GC0,
                    GV0,
                    inverse,
                    self._deltaT,
                    self._time_end,
                    self._time_per_storage,
                    self._next_storage_time,
                )
            )
        self._GC_list.extend(positions)
        self._GV_list.extend(velocities)
        self._GA_list.extend(accelerations)
        self._time_list.extend(times)
        self._next_storage_time += (len(times) - 1) * self._time_per_storage
        self.GC = positions[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
