from ..loads import LoadParameters

class WorkCondition:
    """Absolute targets for every load in a named step."""

    name: str
    load_parameters: dict[str, LoadParameters]
    def __init__(
        self, name: str, load_parameters: dict[str, LoadParameters] = ...
    ) -> None: ...
    def set_load_parameters(self, name: str, parameters: LoadParameters) -> None: ...
