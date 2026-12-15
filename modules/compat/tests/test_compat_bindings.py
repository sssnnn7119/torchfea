"""Exercise the optional importer through the public ctypes package."""

import sys
from pathlib import Path

import torch
import torchfea as fe


def main(output: Path) -> None:
    """Check both legacy layouts and solve from the converted model archive."""
    fixtures = Path(__file__).parent
    output.mkdir(parents=True, exist_ok=True)
    model = fe.compat.load_legacy_model(fixtures / "capi-model.npz")
    assert not model.has_assembly()
    assert list(model.solver.options.worker_devices) == ["cpu"]
    assert model.solver.get_step_names() == ["legacy"]
    assert model.solver.get_parent("legacy") is None
    pressure = model.solver.get_step("legacy").load_parameters["pressure"]
    assert abs(pressure.pressure.item() - 0.02) < 1e-8

    path = output / "pressure.tfea"
    model.save_model(path)
    restored = fe.load_model(path)
    assert restored.solver.get_step_names() == ["legacy"]
    (result,) = restored.solve()
    assert result.converged and torch.isfinite(result.gc).all()
    coupled = fe.compat.load_legacy_model(
        fixtures / "hash-model.npz", devices=("cpu", torch.device("cpu"))
    )
    assert list(coupled.solver.options.worker_devices) == ["cpu", "cpu"]
    assert "rp" in coupled.definition.reference_points
    try:
        fe.compat.load_legacy_model(path)
    except RuntimeError as error:
        assert "model_hash.npy" in str(error)
    else:
        raise AssertionError("A current model was accepted as a legacy archive")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
