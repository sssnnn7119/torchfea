import os
from collections.abc import Sequence

from .component import Device
from .controller import FEAController

def load_legacy_model(
    path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
) -> FEAController: ...
