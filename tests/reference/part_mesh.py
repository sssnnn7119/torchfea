"""Compare mixed-block mesh conversion, gradients and Abaqus part output with the pinned source."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from static_assembly import Fixture, load_baseline


def reference(directory):
    load_baseline(directory)
    from torchfea.model_hash import controller_model_hash
    from torchfea.model import Part
    from torchfea.model.elements import initialize_element

    nodes = (torch.arange(36, dtype=torch.float64).reshape(12, 3) / 7).requires_grad_()
    with torch.no_grad():
        nodes[0] = torch.tensor([-0., 1.e-5, 1.e16])
    part = Part(nodes)
    for name, kind, tag, row in [
        ("z", "C3D4", 12, [3, 2, 1, 0]), ("a", "C3D4", 25, [1, 2, 3, 4]),
        ("w", "C3D6", 90, [0, 1, 2, 5, 6, 7]), ("b", "C3D8", 62, list(range(8))),
    ]:
        part.add_element(initialize_element(kind, torch.tensor([tag]), torch.tensor([row])), name)
    part.add_node_set("z", np.array([4, 2, 1, 2]))
    part.add_node_set("a", np.arange(12))
    part.add_element_set("z", np.array([90, 12]))
    part.add_element_set("a", np.array([25, 62]))
    part.add_surface_set("face", [(np.array([12, 25]), 1)])
    part.merge_elements(["a", "z"], "tet")
    part.merge_elements(["w"], "wedge")
    part.convert_linear_to_quadratic_elements(["tet", "wedge", "b"], ["tet", "wedge2", "b"])
    part.export_inp(directory / "expected.inp", "mixed")
    # Same visible edge items, different full shapes in NumPy's abbreviated face-set repr.
    part.add_surface_set("large", [(np.zeros(1003, dtype=np.int64), 1), (np.zeros(1002, dtype=np.int64), 1)])
    np.savez_compressed(directory / "python-part.npz", data=part._serialize(), model_hash=controller_model_hash(part))
    fixture = Fixture()
    for key, value in {"nodes": part.nodes, "midpoints": part.mid_pt_idxmap_torch,
                       "grad": torch.autograd.grad(part.nodes.square().sum(), nodes)[0]}.items():
        fixture.register_buffer(key, value.detach().clone())
    torch.jit.script(fixture).save(str(directory / "part.pt"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference(directory)
        subprocess.run([sys.argv[1], str(directory)], check=True)
        with (np.load(directory / "python-part.npz", allow_pickle=True) as original,
              np.load(directory / "native-part.npz", allow_pickle=True) as restored):
            assert original["data"][0]["mid_pt_idxmap"] == restored["data"][0]["mid_pt_idxmap"]
        assert (directory / "actual.inp").read_bytes() == (directory / "expected.inp").read_bytes()
