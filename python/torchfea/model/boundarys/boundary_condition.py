from dataclasses import dataclass


@dataclass(frozen=True)
class Boundary_Condition:
    """Specifies fixed translations on a native node set."""

    instance_name: str
    set_nodes_name: str
    indexDoF: tuple = (0, 1, 2)
