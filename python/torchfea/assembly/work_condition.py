from __future__ import annotations

from dataclasses import dataclass, field

from .._ffi import call, names
from ..loads import LoadParameters


@dataclass
class WorkCondition:
    """Absolute targets for every load in a named step."""

    name: str
    load_parameters: dict[str, LoadParameters] = field(default_factory=dict)

    def set_load_parameters(self, name: str, parameters: LoadParameters) -> None:
        self.load_parameters[name] = parameters

    def _native(self):
        step = call("create_WorkCondition", self.name)
        for name, params in self.load_parameters.items():
            if not isinstance(params, LoadParameters):
                raise TypeError(f"Expected LoadParameters for {name}")
            call("WorkCondition_set_load_parameters", step, name, params._native())
        return step

    @classmethod
    def _read(cls, h):
        return cls(
            call("WorkCondition_get_name", h),
            {
                name: LoadParameters._read(
                    call("WorkCondition_get_load_parameters", h, name)
                )
                for name in names(h, "WorkCondition_get_load")
            },
        )
