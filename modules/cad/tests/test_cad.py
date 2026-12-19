"""CAD C API, mesh ownership and topology regression tests."""

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import torchfea as fe
from torchfea import cad


def volume(mesh):
    xyz = mesh.nodes[mesh.connectivity]
    det = torch.linalg.det(xyz[:, 1:] - xyz[:, :1])
    if (det <= 0).any():
        raise AssertionError("Inverted tetrahedron")
    return float(det.sum() / 6)


def area(mesh, name):
    topology = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    result = 0.0
    for block, rows, side in mesh.surfaces[name].groups:
        if block != "C3D4":
            raise AssertionError(block)
        a, b, c = mesh.nodes[mesh.connectivity[rows][:, topology[side]]].unbind(1)
        result += float(torch.linalg.cross(b - a, c - a).norm(dim=-1).sum()) / 2
    return result


class HistoryTest(unittest.TestCase):
    def test_missing_library(self):
        code = """
import torchfea as fe
h=fe.cad.CADHistory()
h.add_box()
try:
    h.mesh()
except fe.Error as error:
    assert 'TORCHFEA_GMSH_LIBRARY' in str(error), error
else:
    raise AssertionError('An explicit missing Gmsh library was ignored')
assert fe.StaticOptions().maximum_iteration > 0
"""
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            env={
                **os.environ,
                "TORCHFEA_GMSH_LIBRARY": str(Path.cwd() / "missing-gmsh"),
            },
        )

    def test_json(self):
        h = cad.CADHistory(0.5)
        block = h.add_operation(cad.Box(dx=2), "block")
        tool = h.add_cylinder(radius=0.5)
        h.cut(block.id, tool.id)
        h.add_surface_set("all")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "模型.json"
            h.save(path)
            self.assertEqual(cad.CADHistory.load(path), h)
            h.translate(block.id)
            with self.assertRaisesRegex(ValueError, "consumed"):
                h.save(path)

    def test_open_shell(self):
        b = cad.CADBoundary()
        with self.assertRaisesRegex(fe.Error, "closed"):
            b.set_exterior(
                cad.TriangleMesh(
                    torch.eye(4, 3),
                    torch.tensor([[0, 1, 2], [1, 2, 3], [0, 2, 3], [1, 2, 3]]),
                )
            )


class MeshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = cad.CADHistory(1.0)
        h.add_box(dx=1, dy=1, dz=1)
        try:
            h.preview()
        except fe.Error as error:
            if "Cannot load Gmsh" in str(error) and not os.environ.get(
                "TORCHFEA_GMSH_LIBRARY"
            ):
                raise unittest.SkipTest(str(error)) from error
            raise

    def test_fragments(self):
        h = cad.CADHistory(0.45)
        left = h.add_box(dx=2, dy=2, dz=2)
        right = h.add_box(x=1, dx=2, dy=2, dz=2)
        h.fragment(left.id, right.id)
        tag = int(h.preview().surface_tags[0])
        h.add_surface_set(tag, "wall")
        h.add_node_set(f"cad:surface:{tag}", "wall_nodes")
        h.add_node_set("cad:curve:1", "edge")
        h.add_surface_set("all", "outside")
        h.add_element_set("cad:volume:1", "region")
        mesh = h.mesh_data()
        self.assertAlmostEqual(volume(mesh), 12.0)
        self.assertAlmostEqual(area(mesh, "outside"), 32.0)
        self.assertTrue(
            torch.equal(
                mesh.node_sets["wall_nodes"], mesh.node_sets["surface_wall_nodes"]
            )
        )
        self.assertTrue(
            torch.equal(mesh.element_sets["region"], mesh.element_sets["gmsh_volume_1"])
        )
        part = mesh.to_part(2)
        self.assertEqual(part.order, 2)
        self.assertEqual(list(part.elements), ["C3D4"])
        self.assertFalse(part.get_element("C3D4").materials)

    def test_cavity(self):
        h = cad.CADHistory(0.5)
        h.add_box(dx=2, dy=2, dz=2)
        outer = h.preview()
        b = cad.CADBoundary()
        b.set_exterior(outer)
        name = b.add_cavity(cad.TriangleMesh(0.5 * outer.nodes + 0.5, outer.triangles))
        self.assertEqual(name, "surface_1_All")
        mesh = b.mesh_data(0.5)
        self.assertAlmostEqual(volume(mesh), 7.0)
        self.assertAlmostEqual(area(mesh, name), 6.0)
        self.assertAlmostEqual(area(mesh, "surface_0_All"), 24.0)
        self.assertEqual(len(mesh.node_sets[name]), len(outer.nodes))

    def test_operations(self):
        for kind, expected in (("cut", 4), ("fuse", 12), ("intersect", 4)):
            h = cad.CADHistory(0.7)
            a = h.add_box(dx=2, dy=2, dz=2)
            b = h.add_box(x=1, dx=2, dy=2, dz=2)
            op = getattr(h, kind)(a.id, b.id)
            op = h.translate(op.id)
            op = h.rotate(op.id)
            op = h.dilate(op.id, sx=2)
            h.mirror(op.id)
            self.assertAlmostEqual(volume(h.mesh_data()), expected * 2)
        for shape in [
            cad.Cone(),
            cad.Sphere(),
            cad.Cylinder(),
            cad.Wedge(),
            cad.Torus(),
        ]:
            with self.subTest(shape=shape):
                h = cad.CADHistory(2.0)
                h.add_operation(shape)
                self.assertGreater(volume(h.mesh_data()), 0)

    def test_step(self):
        with tempfile.TemporaryDirectory() as directory:
            h = cad.CADHistory(0.6)
            h.add_box(dx=1, dy=2, dz=3)
            path = Path(directory) / "test.step"
            h.export_step(path)
            imported = cad.CADHistory(0.6)
            imported.import_step(path)
            imported.save(path.with_suffix(".json"))
            path.unlink()
            loaded = cad.CADHistory.load(path.with_suffix(".json"))
            self.assertAlmostEqual(volume(loaded.mesh_data()), 6.0)

    def test_cleanup_and_concurrency(self):
        h = cad.CADHistory(0.6)
        h.add_box(dx=1, dy=1, dz=1)
        h.add_surface_set(99999)
        with self.assertRaises(ValueError):
            h.mesh()
        h.sets.clear()
        with ThreadPoolExecutor(2) as pool:
            for mesh in pool.map(h.mesh_data, [0.4, 0.5, 0.6, 0.7]):
                self.assertAlmostEqual(volume(mesh), 1.0)

    def test_external_session(self):
        if os.getenv("TORCHFEA_GMSH_LIBRARY"):
            self.skipTest("An explicit SDK may differ from the Python package")
        try:
            import gmsh
        except ImportError:
            self.skipTest("Python Gmsh not installed")
        gmsh.initialize()
        try:
            gmsh.model.add("caller")
            h = cad.CADHistory()
            h.add_box()
            with self.assertRaisesRegex(fe.Error, "already initialized"):
                h.preview()
            self.assertEqual(gmsh.model.getCurrent(), "caller")
        finally:
            gmsh.finalize()


if __name__ == "__main__":
    unittest.main()
