"""Exercise the public Python topology API, including the native callback boundary."""

import tempfile
import unittest
from pathlib import Path

import torch
import torchfea as fe


def parameters(rho):
    return (
        fe.WeightedMaterialParameters(1e-4 + (1 - 1e-4) * rho.pow(3)),
        fe.FSkewPenaltyParameters(0.2 * (1 - rho).square()),
    )


def cube(rho):
    nodes = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
    matrix = fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.3))
    ratio, penalty = parameters(rho)
    block = fe.C3D8Definition([list(range(8))])
    block.add_material(fe.WeightedMaterialDefinition(matrix, ratio), "matrix", [0])
    block.add_energy(fe.FSkewPenaltyDefinition(penalty), "void")
    part = fe.PartDefinition(fe.PartParameters(nodes), order=2)
    part.add_element(block, "body")
    part.add_node_set([0, 1, 2, 3], "base")
    part.add_surface(fe.SurfaceDefinition([("body", [0], 1)]), "top")
    model = fe.AssemblyDefinition()
    model.add_part(part, "cube")
    model.add_instance(fe.InstanceDefinition("cube"), "i")
    model.add_boundary(fe.BoundaryConditionDefinition("i", "base"))
    model.add_load(fe.PressureDefinition("i", "top"), "pressure")
    controller = fe.FEAController(model, fe.StaticOptions(tolerance=1e-11))
    controller.solver.add_step(
        fe.WorkCondition("press", {"pressure": fe.PressureParameters(0.04)})
    )
    return controller


def apply_design(definition, rho):
    block = definition.get_part("cube").get_element("body")
    ratio, penalty = parameters(rho)
    block.get_material("matrix").parameters = ratio
    block.get_energy("void").parameters = penalty


class TopologyTest(unittest.TestCase):
    def setUp(self):
        self.rho = torch.linspace(0.4, 0.9, 27, dtype=torch.double).reshape(1, 27)

    def test_archive_and_nested_views(self):
        controller = cube(self.rho)
        original = controller.solve()[0]
        self.assertTrue(original.converged)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "topology.tfea"
            controller.save_model(path)
            restored = fe.load_model(path)
            self.assertEqual(restored.solver.get_step_names(), ["press"])
        block = restored.definition.parts["cube"].elements["body"]
        self.assertEqual(block.material_element_indices["matrix"].tolist(), [0])
        self.assertIsInstance(block.material.material, fe.LinearElasticDefinition)
        ratio, penalty = parameters(self.rho)
        torch.testing.assert_close(
            block.material.parameters.material_ratio, ratio.material_ratio
        )
        torch.testing.assert_close(
            block.get_energy("void").parameters.penalty_factor, penalty.penalty_factor
        )
        result = restored.solve()[0]
        self.assertTrue(result.converged)
        torch.testing.assert_close(result.gc, original.gc)
        restored.assembly.prepare()
        body = restored.assembly.get_part("cube").get_element("body")
        self.assertIsInstance(body, fe.C3D20)
        self.assertEqual(body.get_shape_hessians().shape, (1, 27, 20, 3, 3))
        self.assertIsInstance(body.material, fe.topology.WeightedMaterial)
        self.assertIsInstance(body.energies["void"], fe.FSkewPenalty)
        base = body.material.get_material()
        with self.assertRaises(AttributeError):
            base.parameters = fe.LinearElasticParameters(12.0, 0.3)
        block.material.material.parameters = fe.LinearElasticParameters(12.0, 0.3)
        x = self.rho.clone().requires_grad_()
        apply_design(restored.definition, x)
        restored.initialize().prepare()
        body = restored.assembly.get_part("cube").get_element("body")
        self.assertEqual(body.material.get_material().E.item(), 12.0)
        mat = body.material
        torch.testing.assert_close(mat.material_ratio, ratio.material_ratio)
        torch.testing.assert_close(
            body.get_energy("void").parameters.penalty_factor, penalty.penalty_factor
        )
        weights = body.get_weights()
        volume = mat.get_volume_fraction(x)
        torch.testing.assert_close(
            torch.autograd.grad(volume, x)[0], weights / weights.sum()
        )

    def test_independent_energy(self):
        controller = cube(self.rho)
        block = controller.definition.parts["cube"].elements["body"]
        block.delete_material()
        name = block.add_energy(
            fe.FSkewPenaltyDefinition(fe.FSkewPenaltyParameters(0.1))
        )
        self.assertEqual(name, "FSkewPenalty_0")
        block.delete_energy("void")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "energy.tfea"
            controller.save_model(path)
            restored = fe.load_model(path)
            self.assertEqual(restored.solver.get_step_names(), ["press"])
        body = restored.initialize().get_part("cube").get_element("body")
        restored.assembly.prepare()
        prepared_model = body.energies[name]
        self.assertEqual(prepared_model.penalty_factor.shape, (1, 27))
        u = (
            torch.arange(60, dtype=torch.double)
            .sin()
            .reshape(1, 20, 3)
            .requires_grad_()
        )
        energy = prepared_model.get_potential_energy(u)
        self.assertGreater(energy.item(), 0.0)
        force, tangent = prepared_model.get_force_and_tangent(u)
        torch.testing.assert_close(force, torch.autograd.grad(energy, u)[0])
        torch.testing.assert_close(force, torch.einsum("eabij,ebj->eai", tangent, u))
        self.assertIsNone(prepared_model.get_force_and_tangent(u, False)[1])

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_adjoint(self):
        controller = cube(self.rho)
        results = controller.solve()
        self.assertTrue(results[0].converged)
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
        gradient = analyzer.get_sensitivity(
            "press",
            self.rho,
            apply_design,
            lambda states: states["press"].gc.square().sum(),
        )
        direction = self.rho.flip(1)
        step = 1e-5
        plus = cube(self.rho + step * direction).solve()[0]
        minus = cube(self.rho - step * direction).solve()[0]
        self.assertTrue(plus.converged and minus.converged)
        fd = (plus.gc.square().sum() - minus.gc.square().sum()) / (2 * step)
        self.assertGreater(fd.abs().item(), 1e-7)
        torch.testing.assert_close(
            (gradient * direction).sum(), fd, rtol=2e-5, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
