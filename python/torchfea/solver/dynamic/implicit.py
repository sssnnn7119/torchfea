"""Implicit Newmark integration with the native assembled residual and tangent."""

from time import perf_counter

import torch

from ..basesolver import BaseSolver
from ..sparse_solver import SparseSolver
from .result import DynamicResult


class DynamicImplicitSolver(BaseSolver):
    def __init__(
        self, maximum_iteration=10000, deltaT=1e-2, time_end=1.0, tol_error=1e-5
    ):
        super().__init__()
        self.maximum_iteration = maximum_iteration
        self._deltaT = deltaT
        self._time_end = time_end
        self.tol_error = tol_error
        self._beta = 0.25
        self._gamma = 0.5

    def initialize(self, assembly):
        super().initialize(assembly)
        assembly.initialize_dynamic()
        self._GC_list, self._GV_list, self._GA_list, self._time_list = [], [], [], []

    def set_deltaT(self, deltaT):
        self._deltaT = deltaT

    def get_next_velocity(self, GC_now, GC0, GV0, GA0, deltaT):
        return torch.ops.torchfea.newmark_update(
            GC_now, GC0, GV0, GA0, deltaT, self._beta, self._gamma
        )

    def get_total_energy(self, GC_now, GC0, GV0, GA0, deltaT=None):
        dt = self._deltaT if deltaT is None else deltaT
        velocity, _ = self.get_next_velocity(GC_now, GC0, GV0, GA0, dt)
        return self.assembly._total_Potential_Energy(
            GC=GC_now
        ) + torch.ops.torchfea.kinetic_energy(
            velocity, *self.assembly.assemble_mass_matrix(GC_now)
        )

    def get_incremental_energy(self, GC_now, GC_pre, deltaT=None):
        dt = self._deltaT if deltaT is None else deltaT
        work = torch.ops.torchfea.kinetic_energy(
            GC_now - GC_pre, *self.assembly.assemble_mass_matrix(GC_now)
        )
        return self.assembly._total_Potential_Energy(GC=GC_now) + work / (
            self._beta * dt**2
        )

    def get_incremental_stiffness_matrix(self, GC_now, GC_pre):
        return torch.ops.torchfea.incremental_stiffness(
            *self.assembly.assemble_Stiffness_Matrix(GC=GC_now),
            GC_now - GC_pre,
            *self.assembly.assemble_mass_matrix(GC_now),
            self._deltaT,
            self._beta,
        )

    def get_current_acceleration(self, GC0, GV0):
        residual = self.assembly.assemble_Stiffness_Matrix(GC=GC0)[0]
        mass = SparseSolver.from_coo(
            *self.assembly.assemble_mass_matrix(GC0), GC0.numel()
        )
        return mass.solve(residual)

    def solve(self, GC0=None, GV0=None, *args, **kwargs):
        started = perf_counter()
        report_gc = self.assembly._GC if GC0 is not None else None
        if GC0 is None:
            GC0 = self.assembly._GC
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            self._GC_list, self._GV_list, self._GA_list, self._time_list = (
                torch.ops.torchfea.implicit_dynamics(
                    model,
                    GC0,
                    GV0,
                    *self.assembly.assemble_mass_matrix(GC0),
                    self._deltaT,
                    self._time_end,
                    self._beta,
                    self._gamma,
                    self.maximum_iteration,
                    self.tol_error,
                    report_gc,
                )
            )
        self.GC = self._GC_list[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
