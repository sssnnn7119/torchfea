"""Python model ownership and first-order equilibrium differentiation."""
import ctypes as ct
import os
import weakref

import torch
from torch.autograd.function import once_differentiable

from ._native import ResultInfo, check, lib


class _Result:
    def __init__(self, handle):
        """Takes ownership of a result produced by a successful native solve."""
        self.handle = handle
        weakref.finalize(self, lib.torchfea_free_result, handle)


class _Equilibrium(torch.autograd.Function):
    @staticmethod
    def forward(ctx, model, pressures, tolerance):
        """Solves with a snapshot of the loads and saves the adjoint if requested."""
        values = pressures.detach().contiguous() if pressures is not None else None
        track = pressures is not None and ctx.needs_input_grad[1]
        handle = ct.c_void_p()
        check(lib.torchfea_solve(
            model._handle, values.data_ptr() if values is not None else None,
            values.numel() if values is not None else 0, tolerance, track, None, ct.byref(handle),
        ))
        result = _Result(handle)
        info = ResultInfo()
        check(lib.torchfea_get_result_info(handle, ct.byref(info)))
        displacement = torch.empty((info.node_count, 3), device="cpu", dtype=torch.float64)
        check(lib.torchfea_displacement(handle, displacement.data_ptr(), displacement.numel()))
        if track:
            ctx.result = result
            ctx.count = values.numel()
        return displacement

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        """Applies the retained equilibrium adjoint to the upstream nodal gradient."""
        seed = seed.contiguous()
        gradients = seed.new_empty(ctx.count)
        check(lib.torchfea_pressure_vjp(ctx.result.handle, seed.data_ptr(), seed.numel(),
                                       gradients.data_ptr(), gradients.numel()))
        return None, gradients, None


class FEAController:
    def __init__(self, handle):
        """Takes ownership of an initialized native controller."""
        self._handle = handle
        weakref.finalize(self, lib.torchfea_free_model, handle)

    @classmethod
    def from_inp(cls, path):
        """Reads the solid mesh, named sets and Neo-Hookean material sections."""
        handle = ct.c_void_p()
        check(lib.torchfea_read_inp(os.fspath(path).encode(), ct.byref(handle)))
        return cls(handle)

    @classmethod
    def load_model(cls, path):
        """Restores the model and analysis configuration from a native NPZ archive."""
        handle = ct.c_void_p()
        check(lib.torchfea_load_model(os.fspath(path).encode(), ct.byref(handle)))
        return cls(handle)

    def save_model(self, path):
        """Saves a reproducible native model archive with its source snapshot."""
        check(lib.torchfea_save_model(self._handle, os.fspath(path).encode()))

    def add_pressure(self, instance, surface, value, name=None):
        """Adds follower pressure in model stress units to the named surface."""
        check(lib.torchfea_add_pressure(self._handle, instance.encode(), surface.encode(), value,
                                       None if name is None else name.encode()))

    def fix_nodes(self, instance, node_set):
        """Fixes all translation components of the selected nodes."""
        check(lib.torchfea_fix_nodes(self._handle, instance.encode(), node_set.encode()))

    def add_reference_point(self, location):
        """Returns the index of a new six-degree-of-freedom reference point."""
        reference = ct.c_int32()
        check(lib.torchfea_add_reference_point(self._handle, *location, ct.byref(reference)))
        return reference.value

    def couple(self, instance, node_set, reference_point):
        """Constrains the selected nodes to move rigidly with the reference point."""
        check(lib.torchfea_couple(self._handle, instance.encode(), node_set.encode(), reference_point))

    def solve(self, pressures=None, tolerance=1e-8):
        """Returns nodal displacement with shape (node_count, 3).

        Args:
            pressures: Optional CPU float64 tensor in pressure insertion order.
                Supports first-order reverse-mode derivatives of displacement.
            tolerance: Maximum absolute reduced force for convergence.
        """
        if pressures is not None:
            if pressures.device.type != "cpu" or pressures.dtype != torch.float64:
                raise ValueError("Expected CPU float64 pressures")
            pressures = pressures.reshape(-1)
            if not pressures.numel():
                raise ValueError("Use None to solve with the model's saved loads")
        return _Equilibrium.apply(self, pressures, tolerance)
