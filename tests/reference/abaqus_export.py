"""Compare complete native Abaqus jobs with the pinned controller and converter."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from solid_elements import REVISION


def reference(directory, executable):
    root = Path(__file__).resolve().parents[2]
    names = [f"C3D{n}" for n in (4, 6, 8, 10, 15, 20)]
    paths = [f"examples/element_test/{name}.inp" for name in names]
    archive = directory / "baseline.tar"
    subprocess.run(["git", "archive", f"--output={archive}", REVISION, "src/torchfea", *paths],
                   cwd=root, check=True)
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    sys.path.insert(0, str(directory / "src"))
    import torchfea
    from torchfea.model import loads, boundarys, constraints

    for name, path in zip(names, paths):
        deck = torchfea.FEA_INP()
        deck.read_inp(directory / path)
        controller = torchfea.from_inp(deck)
        controller.export_inp(directory / f"{name}.expected", nlgeom=False)

    source = """*Part,name=part
*Node
1,0,0,0
2,1,0,0
3,0,1,0
4,0,0,1
5,1,1,1
*Element,type=C3D4,elset=first
11,1,2,3,4
*Element,type=C3D4,elset=second
43,2,3,4,5
*Nset,nset=base
1,2,3
*Nset,nset=tip
5
*Solid Section,elset=first,material=steel
,
*Solid Section,elset=second,material=rubber
,
*Surface,type=ELEMENT,name=loaded
43,S3
*End Part
*Material,name=steel
*Elastic
1000,.3
*Density
2
*Material,name=rubber
*Hyperelastic,neo hooke
2,.3
*Density
3
"""
    (directory / "mixed.inp").write_text(source)
    controller = torchfea.from_inp(torchfea.FEA_INP.from_text(source))
    a = controller.assembly
    a.add_instance(torchfea.Instance("part", translation=[0., 0., 2.]), "second 名")
    a.add_reference_point(torchfea.ReferencePoint([1., 1., 1.]), "rp")
    a.add_reference_point(torchfea.ReferencePoint([2., 3., 4.]), "other")
    a.add_constraint(constraints.Couple("part", "tip", "rp"), "couple")
    a.add_boundary(boundarys.Boundary_Condition("part", "base"), "base")
    a.add_boundary(boundarys.Boundary_Condition_RP("rp", [3, 4, 5]), "rotation")
    a.add_load(loads.Concentrate_Force("rp", [3., 0., 0.]), "force")
    a.add_load(loads.Moment("other", [.5, 0., 0.]), "moment")
    a.add_load(loads.BodyForce("part", "C3D4", [0., -6., 0.]), "body")
    a.add_load(loads.Pressure("part", "loaded", 4.), "pressure")
    a.add_load(loads.Penalty_DoF("rp", 1, .2, 50.), "penalty")
    a.add_load(loads.Spring_RP_RP("rp", "other", 2.), "pair")
    a.add_load(loads.Spring_RP_Point("rp", [2., 1., 1.], 3.), "fixed")
    a.add_load(loads.Contact("part", "second 名", "loaded", "loaded"), "contact")
    a.add_load(loads.ContactSelf("part", "loaded"), "self")
    a.add_load(loads.SingleDoFJoint("rp", "other", [.3, .5, .7], [0., 0., 0., 0., 0., 1.], 1e5), "joint")
    controller.export_inp(directory / "mixed.expected", nlgeom=False, native_interactions=True)
    controller.save_model(directory / "mixed-python.npz", if_save_source_code=False)
    subprocess.run([executable, directory], check=True)
    import numpy as np
    with np.load(directory / "mixed-cpp.npz", allow_pickle=True) as data:
        restored = torchfea.FEAController._deserialize(data["data"])
        assert restored.get_model_hash() == controller.get_model_hash()
        assert restored.get_result_compatibility_hash() == controller.get_result_compatibility_hash()
    for name in [*names, "mixed"]:
        expected = (directory / f"{name}.expected").read_bytes()
        actual = (directory / f"{name}.actual").read_bytes()
        if expected != actual:
            import difflib
            diff = difflib.unified_diff(expected.decode().splitlines(), actual.decode().splitlines())
            raise AssertionError(name + "\n" + "\n".join(list(diff)[:40]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        reference(Path(temp), sys.argv[1])
