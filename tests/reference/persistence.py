"""Cross-read model and result NPZ archives, checking strict and compatibility identities."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import torch

from solid_elements import REVISION


def reference(directory, executable):
    archive = directory / "baseline.tar"
    subprocess.run(["git", "archive", f"--output={archive}", REVISION, "src/torchfea"],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    sys.path.insert(0, str(directory / "src"))
    import torchfea as fe
    from torchfea.model.elements import C3D4
    from torchfea.model_hash import controller_model_hash

    materials = [
        fe.materials.LinearElastic(12., .25), fe.materials.NeoHookean(1., 10.),
        fe.materials.NeoHookeanLnJ(2., 11.), fe.materials.MooneyRivlin(.3, .1, 4.),
        fe.materials.Yeoh(.2, .1, .05, 6.), fe.materials.Gent(1.5, 8., 12.),
        fe.materials.ArrudaBoyce(2., 5., 20.), fe.materials.Ogden([2., .5], [1., 3.], 10.),
    ]
    np.savez_compressed(directory / "materials.npz", **{type(m).__name__: m._serialize() for m in materials})

    c = fe.FEAController()
    a = c.assembly = fe.Assembly()
    part = fe.Part(torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]))
    element = C3D4(torch.tensor([41]), torch.tensor([[0, 1, 2, 3]]))
    element.set_materials(fe.materials.LinearElastic(15., .25), name="材料")
    part.add_element(element, "block")
    part.add_node_set("base", np.array([0, 1, 2], dtype=np.int64))
    part.add_node_set("tip", np.array([3], dtype=np.int64))
    part.add_surface_set("extern", [(np.array([41]), side) for side in range(4)])
    part.add_surface_set("top", [(np.array([41]), 2)])
    a.add_part(part, "part")
    a.add_instance(fe.Instance("part", translation=[0., 0., 0.], rotation=[0., 0., 0.]), "instance")
    a.add_boundary(fe.boundarys.Boundary_Condition("instance", "base"), "fix")
    a.add_boundary(fe.boundarys.Boundary_Condition("instance", "tip", [0, 1]), "guide")
    a.add_load(fe.loads.Pressure("instance", "top", .02), "pressure")
    c.solver = fe.solver.StaticImplicitSolver()
    c.save_model(directory / "python-model.npz")
    with np.load(directory / "python-model.npz", allow_pickle=True) as archive:
        assert "source_code" in archive.files
        data = archive["data"]
        solver = data[0]["solver"][0]
        for field in ("initial_increment", "maximum_increment", "minimum_increment",
                      "cutback_factor", "growth_factor", "maximum_cutbacks"):
            del solver[field]
        np.savez_compressed(directory / "old-model.npz", data=data, model_hash=archive["model_hash"])
    # The pinned exterior reconstruction uses row indices as element labels.
    exterior = part.surfaces._surface_dict.pop("extern")
    c.save_model(directory / "missing-exterior.npz", if_save_source_code=False)
    try:
        fe.load_model(directory / "missing-exterior.npz")
    except ValueError as error:
        (directory / "exterior-error").write_text(str(error))
    else:
        raise AssertionError("The pinned reader accepted a missing exterior on noncontiguous labels")
    part.surfaces["extern"] = exterior
    hashes = [c.get_model_hash(), c.get_result_compatibility_hash()]
    a._loads["pressure"].pressure = .05
    hashes += [c.get_model_hash(), c.get_result_compatibility_hash()]
    saved = fe.load_model(directory / "python-model.npz")
    saved.assembly._loads["pressure"].pressure = .05
    solved = saved.solve(if_initialize=False)
    assert solved.converged
    np.savetxt(directory / "displacements", solved.GC.detach().numpy())
    assert hashes[0] != hashes[2] and hashes[1] == hashes[3]
    (directory / "ids").write_text("\n".join(hashes))
    condition = fe.WorkCondition()
    condition.load_info["pressure"] = torch.tensor([[.125], [2.]])
    condition.load_enabled["pressure"] = None
    condition.boundary_enabled["fix"] = False
    condition.ins_enabled["instance"] = True
    result = fe.solver.StaticResult(torch.tensor([.5, 1.]), condition, total_time=.25,
                                   time_items={"a": [.125, 1.5], "b": []}, converged=False,
                                   model_hash="严格", compatibility_hash="older")
    result.save(directory / "python-result.npz")
    with np.load(directory / "python-result.npz", allow_pickle=True) as data:
        np.savez_compressed(directory / "old-result.npz", **{k: data[k] for k in data if k != "compatibility_hash"})
        np.savez_compressed(directory / "no-condition.npz", **{k: data[k] for k in data if k != "work_conditions"},
                            work_conditions=np.array(None, dtype=object))
    class ScaledPressure(fe.loads.Pressure):
        _serialized_attributes = [*fe.loads.Pressure._serialized_attributes, "scale"]

        def get_stiffness(self, *args, **kwargs):
            entries = super().get_stiffness(*args, **kwargs)
            return tuple(v * self.scale if i % 2 else v for i, v in enumerate(entries))

        def get_potential_energy(self, RGC):
            return self.scale * super().get_potential_energy(RGC)

    custom = fe.load_model(directory / "python-model.npz")
    pressure = ScaledPressure("instance", "top", .025)
    pressure.scale = 2.
    custom.assembly._loads["pressure"] = pressure
    custom.save_model(directory / "custom-python.npz")
    custom = fe.load_model(directory / "custom-python.npz")
    expected = custom.solve(if_initialize=False)
    assert expected.converged
    (directory / "custom-hash").write_text(custom.get_model_hash())
    np.savetxt(directory / "custom-displacement", expected.GC.detach().numpy())
    subprocess.run([executable, directory], check=True)
    restored = fe.load_model(directory / "custom-cpp.npz")
    assert type(restored.assembly._loads["pressure"]) is ScaledPressure
    assert restored.assembly._loads["pressure"].scale == 2.
    assert restored.get_model_hash() == custom.get_model_hash()
    assert torch.allclose(restored.solve(if_initialize=False).GC, expected.GC, atol=1e-10, rtol=1e-9)
    with np.load(directory / "native-materials.npz", allow_pickle=True) as archive:
        for material in materials:
            restored = type(material)._deserialize(archive[type(material).__name__].item())
            assert controller_model_hash(restored) == controller_model_hash(material)
    loaded = fe.load_model(directory / "cpp-model.npz")
    assert loaded.get_model_hash() == hashes[2]
    assert loaded.get_result_compatibility_hash() == hashes[3]
    loaded_result = fe.solver.StaticResult.load(directory / "cpp-result.npz")
    assert torch.equal(result.GC, loaded_result.GC)
    assert loaded_result.time_items == result.time_items and loaded_result.total_time == result.total_time
    assert loaded_result.model_hash == result.model_hash and loaded_result.compatibility_hash == result.compatibility_hash
    assert loaded_result.converged == result.converged
    assert loaded_result.work_conditions.load_enabled == condition.load_enabled
    assert torch.equal(loaded_result.work_conditions.load_info["pressure"], condition.load_info["pressure"])
    assert not loaded_result.if_factorized and not loaded_result.jacobian
    for name in ("cpp-model.npz", "custom-cpp.npz"):
        with np.load(directory / name) as archive:
            assert set(archive.files) == {"data", "model_hash"}

    expected_names = {"Serializable"}
    expected_names.update(
        name for name, cls in fe.Serializable._subclasses.items()
        if cls.__module__.startswith(("torchfea.model.", "torchfea.solver.", "torchfea.controller"))
        and not cls.__module__.startswith("torchfea.solver.dynamic.")
    )
    assert set((directory / "builtin-names").read_text().splitlines()) == expected_names


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        reference(Path(temp), sys.argv[1])
