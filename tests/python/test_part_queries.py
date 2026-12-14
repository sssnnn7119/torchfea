"""Exercise mesh, material and integration queries through the public ctypes bindings."""

import unittest

import torch
from test_bindings import model

import torchfea as fe


class PartQueries(unittest.TestCase):
    def test_resolved_mesh(self):
        """Separate original selections from the generated midside nodes."""
        controller = model(order=2)
        source = controller.definition.get_part("P")
        source.add_node_set([0, 1], "edge")
        source.get_node_set("edge").zero_()
        self.assertEqual(source.get_node_set("edge").tolist(), [0, 1])
        assembly = controller.initialize()
        part = assembly.get_part("P")
        self.assertEqual(part.get_node_count(), 10)
        self.assertEqual(part.get_nodes().shape, (4, 3))
        self.assertEqual(part.get_reference_nodes().shape, (10, 3))
        selections = part.get_node_sets()
        self.assertEqual(set(selections), {"base", "edge", "tip"})
        self.assertEqual(selections["edge"].tolist(), [0, 1, 4])
        selections["edge"].zero_()
        self.assertEqual(part.get_node_set("edge").tolist(), [0, 1, 4])
        self.assertEqual(part.get_surface_connectivity("face"), ((1, 2, 3, 7, 9, 8),))
        assembly.prepare()
        face = part.get_surface("face")
        self.assertEqual(face.get_group_count(), 1)
        self.assertEqual(face.get_connectivity().tolist(), [[1, 2, 3, 7, 9, 8]])
        torch.testing.assert_close(
            face.get_normals().norm(dim=2), face.get_det_jacobian()
        )

    def test_mixed_face_order(self):
        """Keep quadrilateral and triangular rows in selection order before preparation."""
        controller = fe.FEAController()
        mesh = fe.PartDefinition(
            fe.PartParameters(
                [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]]
            )
        )
        law = fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.25))
        mesh.add_element(fe.elements.C3D6Definition([[0, 1, 2, 3, 4, 5]], law), "wedge")
        mesh.add_surface(
            fe.SurfaceDefinition([("wedge", [0], 2), ("wedge", [0], 0)]), "mix"
        )
        controller.definition.add_part(mesh, "P")
        controller.definition.add_instance(fe.InstanceDefinition("P"), "i")
        part = controller.initialize().get_part("P")
        self.assertEqual(
            part.get_surface_connectivity("mix"), ((0, 1, 4, 3), (0, 2, 1))
        )

    def test_definition_removal(self):
        """Deleted inputs stay out of the model built from the edited definition."""
        controller = model()
        mesh = controller.definition.get_part("P")
        mesh.add_element(mesh.get_element("solid"), "extra")
        mesh.add_node_set([1], "extra")
        mesh.add_surface(mesh.get_surface("face"), "extra")
        mesh.delete_element("extra")
        mesh.delete_node_set("extra")
        mesh.delete_surface("extra")
        self.assertNotIn("extra", mesh.elements)
        self.assertNotIn("extra", mesh.surfaces)
        self.assertNotIn("extra", controller.initialize().get_part("P").get_node_sets())

    def test_material_response(self):
        """Compare the element stress with direct evaluation and automatic differentiation."""
        controller = model()
        assembly = controller.initialize()
        part = assembly.get_part("P")
        nodes = part.get_nodes().requires_grad_()
        part.parameters = fe.PartParameters(nodes)
        assembly.prepare()
        block = part.get_element("solid")
        indices, volumes = block.get_nodal_volumes()
        torch.testing.assert_close(indices, torch.arange(4))
        torch.testing.assert_close(
            volumes, torch.full((4,), 1.0 / 24, dtype=nodes.dtype)
        )
        volume_gradient = torch.autograd.grad(volumes.sum(), nodes)[0]
        self.assertAlmostEqual(volume_gradient[3, 2].item(), 1.0 / 6)

        material = block.get_material()
        displacement = nodes.detach() * 0.02
        F = block.get_deformation_gradient(displacement).detach().requires_grad_()
        with self.assertRaisesRegex(ValueError, "floating-point"):
            material.strain_energy_density_C3(F.long())
        with self.assertRaisesRegex(ValueError, "gradients"):
            material.material_Constitutive_C3(F[0, 0])
        with self.assertRaisesRegex(ValueError, "integration point"):
            block.get_first_piola_stress_from_gradient(F.expand(1, 2, 3, 3))
        energy = material.strain_energy_density_C3(F)
        stress, tangent = material.material_Constitutive_C3(F)
        self.assertEqual(tangent.shape, (1, 1, 3, 3, 3, 3))
        torch.testing.assert_close(
            energy, block.get_strain_energy_density(displacement)
        )
        torch.testing.assert_close(stress, torch.autograd.grad(energy.sum(), F)[0])
        torch.testing.assert_close(stress, block.get_first_piola_stress(displacement))
        torch.testing.assert_close(
            stress, block.get_first_piola_stress_from_gradient(F)
        )
        stress_only, skipped = material.material_Constitutive_C3(F, tangent=False)
        self.assertIsNone(skipped)
        torch.testing.assert_close(stress_only, stress)
        material.mu.zero_()
        self.assertAlmostEqual(material.mu.item(), 0.45)


if __name__ == "__main__":
    unittest.main()
