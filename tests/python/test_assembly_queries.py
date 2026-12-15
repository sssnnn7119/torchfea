"""Assembly queries on the CPU model and prepared postprocessing data."""

import unittest

import torch
import torchfea as fe
from test_bindings import model


class AssemblyQueries(unittest.TestCase):
    """Check placement, global numbering and work-condition bindings."""

    def test_placed_selection_and_local_displacement(self):
        """Compare selected quadratic nodes and a rotated displacement to tensor expressions."""
        controller = model(order=2)
        controller.definition.add_instance(fe.InstanceDefinition("P"), "first")
        part = controller.definition.get_part("P")
        nodes = part.parameters.nodes.requires_grad_()
        rotation = torch.tensor(
            [0.1, 0.2, -0.3], dtype=torch.float64, requires_grad=True
        )
        translation = torch.tensor(
            [0.5, 1.0, 0.0], dtype=torch.float64, requires_grad=True
        )
        controller.definition.get_instance("ins").parameters = fe.InstanceParameters(
            translation, rotation
        )
        assembly = controller.initialize()
        instance = assembly.get_instance("ins")
        rgc = torch.arange(
            assembly.get_num_rgc_dofs(), dtype=torch.float64
        ).requires_grad_()
        rows = torch.tensor([9, 0, 9], dtype=torch.int32)
        self.assertEqual(instance.get_rgc_slice(), (30, 60))
        self.assertEqual(
            instance.get_node_rgc_indices(rows).tolist(),
            [57, 58, 59, 30, 31, 32, 57, 58, 59],
        )
        point = assembly.get_reference_point("rp")
        indices = point.get_translation_indices()
        self.assertEqual(indices.tolist(), [60, 61, 62])
        indices.zero_()
        self.assertEqual(point.get_translation_indices().tolist(), [60, 61, 62])
        self.assertEqual(instance.get_nodes([]).shape, (0, 3))
        self.assertEqual(instance.get_node_rgc_indices([]).shape, (0,))

        for prepared in (False, True):
            if prepared:
                assembly.prepare()
            selected = instance.get_nodes(rows)
            local = instance.get_local_displacement(rgc)
            expected_nodes = instance.nodes.index_select(0, rows.long())
            expected_local = (
                rgc[30:60].view(-1, 3) @ instance.get_rotation_matrix()
            ).flatten()
            torch.testing.assert_close(selected, expected_nodes)
            torch.testing.assert_close(local, expected_local)
            inputs = (nodes, translation, rotation, rgc)
            expected = torch.autograd.grad(
                expected_nodes.sum() + expected_local.sum(), inputs, retain_graph=True
            )
            actual = torch.autograd.grad(
                selected.sum() + local.sum(), inputs, retain_graph=True
            )
            for derivative, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(derivative, reference)
            selected.zero_()
            torch.testing.assert_close(instance.get_nodes([9, 0, 9]), expected_nodes)

    def test_preparation_and_load_state(self):
        """A fresh preparation releases the applied condition, including on failure."""
        controller = model()
        assembly = controller.initialize()
        load = assembly.get_load("load")
        target = fe.WorkCondition("trial", {"load": fe.PressureParameters(0.1)})
        self.assertIs(assembly.is_prepared(), False)
        self.assertIs(load.has_parameters(), False)
        assembly.prepare()
        self.assertIs(assembly.is_prepared(), True)
        assembly.apply(None, target)
        self.assertIs(load.has_parameters(), True)
        assembly.prepare()
        self.assertIs(load.has_parameters(), False)
        assembly.apply(None, target)
        mesh = controller.definition.get_part("P")
        valid_nodes = mesh.parameters.nodes
        mesh.parameters = fe.PartParameters(torch.zeros_like(valid_nodes))
        self.assertTrue(assembly.is_prepared())
        torch.testing.assert_close(
            assembly.get_instance("ins").get_nodes(), valid_nodes
        )
        assembly = controller.initialize()
        part = assembly.get_part("P")
        load = assembly.get_load("load")
        with self.assertRaises(RuntimeError):
            assembly.prepare()
        self.assertFalse(assembly.is_prepared())
        self.assertFalse(load.has_parameters())
        block = part.get_element("solid")
        for query in (
            block.get_nodal_volumes,
            block.get_weights,
            block.get_jacobian,
            block.get_gradients,
        ):
            with self.assertRaisesRegex(ValueError, "prepare"):
                query()
        mesh.parameters = fe.PartParameters(valid_nodes)
        assembly = controller.initialize()
        block = assembly.get_part("P").get_element("solid")
        points = block.get_gaussian_points()
        assembly.prepare()
        torch.testing.assert_close(points, block.get_gaussian_points())
        self.assertTrue(assembly.is_prepared())

    def test_invalid_inputs(self):
        """Reject malformed node selections and incomplete assembly displacements."""
        controller = model()
        assembly = controller.initialize()
        instance = assembly.get_instance("ins")
        for query in (instance.get_nodes, instance.get_node_rgc_indices):
            with self.assertRaises(TypeError):
                query([0.5])
            with self.assertRaises(ValueError):
                query(torch.tensor([[1]]))
            for row in (-1, 4):
                with self.assertRaises(KeyError):
                    query([row])
        for rgc in (
            torch.zeros(18, dtype=torch.float32),
            torch.zeros(12, dtype=torch.float64),
            torch.zeros((6, 3), dtype=torch.float64),
        ):
            with self.assertRaises(ValueError):
                instance.get_local_displacement(rgc)


if __name__ == "__main__":
    unittest.main()
