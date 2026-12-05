import torch

from .base import ContinuousLoad


class Pressure(ContinuousLoad):
    _serialized_attributes = ["surface_set", "instance_name", "_parameters"]

    def __init__(
        self, instance_name: str, surface_set: str, pressure: float | torch.Tensor
    ):
        super().__init__()
        self.instance_name = instance_name
        self.surface_set = surface_set
        self.pressure = pressure

    @property
    def pressure(self):
        return self._parameters.reshape(())

    @pressure.setter
    def pressure(self, value):
        self._parameters = torch.as_tensor(
            value, dtype=torch.float64, device="cpu"
        ).reshape(1)

    def initialize(self, assembly):
        """Binds the pressure face tables and their instance coordinate offset."""
        super().initialize(assembly)
        instance = assembly.get_instance(self.instance_name)
        self._load_index = instance._RGC_index
        self.surface_element = instance.surfaces.get_elements(self.surface_set)

    def _response(self, RGC, order):
        instance = self._assembly.get_instance(self.instance_name)
        return torch.ops.torchfea.surface_pressure(
            instance.nodes + RGC[self._load_index],
            [surface._elems for surface in self.surface_element],
            self.pressure,
            instance._index_start,
            order,
        )

    def _get_stiffness(self, RGC, if_onlyforce=False, *args, **kwargs):
        """Returns force and optional tangent in global redundant-coordinate indexing."""
        return tuple(self._response(RGC, 1 if if_onlyforce else 2))

    def _get_potential_energy(self, RGC):
        """Returns the external work of the surface pressure."""
        return self._response(RGC, 0)[0]
