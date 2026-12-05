from ..controller import FEAController
from ..inp import FEA_INP


def inp_to_controller(inp: FEA_INP) -> FEAController:
    """Creates an independent controller from the reader's parsed native model."""
    if inp._model is None:
        raise ValueError("Call read_inp before from_inp")
    return FEAController(inp._model.clone())
