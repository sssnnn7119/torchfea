from dataclasses import dataclass


@dataclass(frozen=True)
class Couple:
    """Specifies a node set rigidly coupled to a named reference point."""

    instance_name: str
    set_nodes_name: str
    rp_name: str
