"""Public ctypes API regression tests on a tetrahedron with one free rotation."""

import logging
import re
import tempfile
import unittest
from pathlib import Path

import torch
import torchfea as fe


def model(height=1.0, order=1):
    c = fe.FEAController(options=fe.StaticOptions(tolerance=1e-12))
    d = c.definition
    part = fe.PartDefinition(
        fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, height]]), order
    )
    mat = fe.materials.NeoHookeanDefinition(fe.NeoHookeanParameters(0.45, 2 / 0.444444))
    part.add_element(fe.elements.C3D4Definition([10], [[0, 1, 2, 3]], mat), "solid")
    part.add_node_set("base", [0, 1, 2])
    part.add_node_set("tip", [3])
    part.add_element_set("all", [10])
    part.add_surface("face", [10], 2)
    d.add_part(part, "P")
    d.add_instance(fe.InstanceDefinition("P"), "ins")
    d.add_reference_point(
        fe.ReferencePointDefinition(fe.ReferencePointParameters([1, 0, 1])), "rp"
    )
    d.add_constraint(fe.CoupleDefinition("ins", "tip", "rp"), "tie")
    d.add_boundary(fe.BoundaryConditionDefinition("ins", "base"), "fixed")
    d.add_boundary(fe.BoundaryConditionRpDefinition("rp", (0, 1, 2, 3, 5)), "hinge")
    d.add_load(fe.loads.PressureDefinition("ins", "face"), "load")
    c.solver.add_step(
        fe.WorkCondition("pressure", {"load": fe.PressureParameters(0.01)})
    )
    return c


def apply_design(assembly, nodes):
    assembly.get_part("P").parameters = fe.PartParameters(nodes)


def rotation(states):
    state = states["pressure"]
    offset, _ = state.runtime.get_rgc_slice("rp")
    return state.runtime.gc_to_rgc(state.gc)[offset + 4]


def norm_squared(states):
    return states["pressure"].jacobian["load"].square().sum()


def objectives(height):
    controller = model(height)
    result = controller.solve()[0]
    jacobian = controller.sensitivity_analyzer.get_jacobian("pressure")["pressure"][
        "load"
    ]
    return torch.stack((result.gc[0], jacobian.square().sum()))


class Bindings(unittest.TestCase):
    def test_import_named_part(self):
        source = model()
        deck = fe.FeaInp.from_controller(source)
        with self.assertRaisesRegex(KeyError, "Missing"):
            deck.to_part("Missing")
        part = deck.to_part("P")
        self.assertIsInstance(part, fe.PartDefinition)
        self.assertEqual(part.node_sets["tip"].tolist(), [3])
        self.assertEqual(part.surfaces["face"][0][1], 2)
        block = next(iter(part.elements.values()))
        self.assertIsInstance(block, fe.C3D4Definition)
        self.assertIsInstance(block.material, fe.NeoHookeanDefinition)
        part.parameters.nodes[3, 2] = 2
        original = deck.to_part("P")
        del deck
        torch.testing.assert_close(
            original.parameters.nodes, source.definition.parts["P"].parameters.nodes
        )
        source.definition.parts["P"] = original
        self.assertTrue(source.solve()[0].converged)

    def test_tree_and_runtimes(self):
        controller = model()
        assembly = controller.build_assembly()
        part = assembly.get_part("P")
        self.assertIs(part.get_parent(), assembly)
        with self.assertRaises((KeyError, RuntimeError)):
            part.get_runtime()
        assembly.build_runtimes("cpu")
        runtime = assembly.get_runtime()
        self.assertEqual(runtime.get_num_rgc_dofs(), 18)
        self.assertEqual(runtime.get_num_gc_dofs(), 1)
        self.assertEqual(runtime.get_instance("ins").get_rgc_slice(), (0, 12))
        self.assertEqual(
            assembly.get_constraint("tie").get_runtime().get_output_dofs().tolist(),
            [9, 10, 11],
        )
        self.assertIsInstance(
            assembly.get_boundary("fixed").get_runtime(), fe.BoundaryConditionRuntime
        )
        element = part.get_element("solid")
        self.assertIsInstance(element, fe.C3D4)
        self.assertIsInstance(element.material, fe.NeoHookean)
        self.assertAlmostEqual(element.material.get_runtime().mu.item(), 0.45)
        self.assertEqual(element.get_runtime().get_num_elements(), 1)
        load = assembly.get_load("load")
        self.assertIsInstance(load, fe.loads.BaseLoad)
        self.assertIsNone(load.parameters)
        load.parameters = fe.Pressure.Parameters(0.02)
        self.assertAlmostEqual(load.parameters.pressure.item(), 0.02)
        runtime.apply(None, controller.solver.get_step("pressure"))
        self.assertAlmostEqual(load.get_runtime().get_parameter_values().item(), 0.01)
        gc = runtime.get_initial_gc()
        system = runtime.assemble_rgc_system(gc)
        torch.testing.assert_close(system.force, runtime.assemble_rgc_force(gc))
        self.assertEqual(system.stiffness.shape, (18, 18))
        self.assertEqual(runtime.assemble_gc_system(gc).stiffness.shape, (1, 1))
        assembly.build_runtimes()
        with self.assertRaises(ReferenceError):
            runtime.get_num_gc_dofs()
        controller.initialize()
        with self.assertRaises(ReferenceError):
            part.get_nodes()

    def test_promoted_mesh_and_graph(self):
        controller = model(order=2)
        assembly = controller.build_assembly()
        part = assembly.get_part("P")
        leaf = part.nodes.detach().requires_grad_()
        part.set_parameters(fe.PartParameters(leaf))
        assembly.build_runtimes()
        self.assertEqual(part.nodes.shape, (4, 3))
        self.assertIsInstance(part.get_element("solid"), fe.C3D10)
        self.assertEqual(part.get_element("solid").definition.elems.shape, (1, 10))
        nodes = part.get_runtime().nodes
        self.assertEqual(nodes.shape, (10, 3))
        self.assertEqual(
            assembly.get_runtime().get_instance("ins").get_num_rgc_dofs(), 30
        )
        torch.testing.assert_close(
            torch.autograd.grad(nodes.sum(), leaf)[0], torch.full_like(leaf, 2.5)
        )

    def test_archives(self):
        c = model()
        c.solver.add_step(
            fe.WorkCondition("hold", {"load": fe.PressureParameters(0.01)})
        )
        c.solver.add_step(
            fe.WorkCondition("release", {"load": fe.PressureParameters(0.0)}),
            parent="pressure",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            c.save_model(path / "test.tfea")
            restored = fe.load_model(path / "test.tfea", devices="cpu")
            self.assertIsNone(restored.solver.get_parent("hold"))
            self.assertEqual(restored.solver.get_parent("release"), "pressure")
            self.assertEqual(
                restored.solver.get_step_names(), ["pressure", "hold", "release"]
            )
            self.assertEqual(restored.definition.loads, c.definition.loads)
            self.assertEqual(
                restored.definition.parts["P"].node_sets["tip"].tolist(), [3]
            )
            results = restored.solve()
            self.assertTrue(all(r.converged for r in results))
            results[0].save(path / "result.tres")
            stored = fe.StaticResult.load(path / "result.tres")
            self.assertEqual(stored.name, "pressure")
            self.assertAlmostEqual(
                stored.work_condition.load_parameters["load"].pressure.item(), 0.01
            )
            torch.testing.assert_close(stored.gc, results[0].gc)
            fe.FeaInp.from_controller(model()).to_inp(path / "test.inp")
            imported = fe.from_inp(path / "test.inp")
            name = next(iter(imported.definition.loads))
            imported.solver = fe.solver.StaticImplicitSolver(tol_error=1e-12)
            imported.solver.add_step(
                fe.WorkCondition("pressure", {name: fe.PressureParameters(0.01)})
            )
            torch.testing.assert_close(imported.solve()[0].gc, stored.gc)

    def test_sensitivity(self):
        c = model()
        c.solve()
        analyzer = c.sensitivity_analyzer
        design = c.assembly.get_part("P").nodes
        grad = analyzer.get_sensitivity(["pressure"], design, apply_design, rotation)
        jac_grad = analyzer.get_jacobian_sensitivity(
            "pressure", "load", design, apply_design, norm_squared
        )
        h = 1e-5
        finite = (objectives(1 + h) - objectives(1 - h)) / (2 * h)
        torch.testing.assert_close(
            torch.stack((grad[3, 2], jac_grad[3, 2])), finite, rtol=1e-5, atol=1e-8
        )

    def test_callback_lifetime_and_errors(self):
        c = model()
        c.solve()
        with self.assertRaisesRegex(RuntimeError, "already running"):
            c.sensitivity_analyzer.get_sensitivity(
                "pressure",
                c.assembly.get_part("P").nodes,
                apply_design,
                lambda states: c.solver.solve(c.assembly)[0].gc[0],
            )
        captured = []

        def fail(states):
            captured.append(states["pressure"].runtime)
            raise ValueError("invalid objective")

        with self.assertRaisesRegex(ValueError, "invalid objective"):
            c.sensitivity_analyzer.get_sensitivity(
                "pressure", c.assembly.get_part("P").nodes, apply_design, fail
            )
        with self.assertRaises(ReferenceError):
            captured[0].get_num_gc_dofs()

    def test_all_load_records(self):
        c = model()
        d = c.definition
        d.add_reference_point(
            fe.ReferencePointDefinition(fe.ReferencePointParameters([2, 0, 1])), "other"
        )
        d.add_instance(fe.InstanceDefinition("P"), "second")
        direction = [1.0, 0.0, 0.0]
        contact = (0.1, 1.0, 0.1, 0.5, 0.25, 0.75)
        records = [
            (
                fe.ConcentrateForceDefinition("rp"),
                fe.ConcentrateForceParameters(direction),
            ),
            (fe.MomentDefinition("rp"), fe.MomentParameters(direction)),
            (fe.BodyForceDefinition("ins", "solid"), fe.BodyForceParameters(direction)),
            (fe.PenaltyDofDefinition("rp", 4), fe.PenaltyDofParameters(1.0, 0.5)),
            (fe.SpringRpRpDefinition("rp", "other"), fe.SpringRpRpParameters(1.0)),
            (
                fe.SpringRpPointDefinition("rp"),
                fe.SpringRpPointParameters(1.0, direction, 0.4),
            ),
            (
                fe.SphericalJointDefinition("rp", "other"),
                fe.SphericalJointParameters(1.0, direction),
            ),
            (
                fe.SingleDoFJointDefinition("rp", "other"),
                fe.SingleDoFJointParameters(1.0, direction, [0, 1, 0]),
            ),
            (
                fe.ContactDefinition("ins", "second", "face", "face"),
                fe.ContactParameters(*contact),
            ),
            (
                fe.ContactSelfDefinition("ins", "face"),
                fe.ContactSelfParameters(*contact),
            ),
        ]
        for definition, params in records:
            name = d.add_load(definition)
            c.solver.get_step("pressure").set_load_parameters(name, params)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.tfea"
            c.save_model(path)
            restored = fe.load_model(path)
        self.assertEqual(restored.definition.loads, d.loads)
        step = restored.solver.get_step("pressure")
        for name, expected in c.solver.get_step("pressure").load_parameters.items():
            actual = step.load_parameters[name]
            self.assertIs(type(actual), type(expected))
            torch.testing.assert_close(vars(actual), vars(expected))

    def test_parallel_roots_and_worker_logs(self):
        c = model()
        c.solver = fe.StaticImplicitSolver(worker_devices=["cpu"] * 4)
        for i in range(4):
            root = f"root_{i}"
            c.solver.add_step(
                fe.WorkCondition(root, {"load": fe.PressureParameters(0.04)})
            )
            c.solver.add_step(
                fe.WorkCondition(f"end_{i}", {"load": fe.PressureParameters(0.06)}),
                parent=root,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            c.save_model(path / "routes.tfea")
            c = fe.load_model(path / "routes.tfea")
            log = path / "workers.log"
            fe.enable_logging(logging.ERROR, log, logging.DEBUG)
            try:
                results = c.solve()
            finally:
                fe.enable_logging()
            text = log.read_text()
        self.assertEqual(len(results), 8)
        self.assertTrue(all(result.converged for result in results))
        for i in range(4):
            self.assertIsNone(c.solver.get_parent(f"root_{i}"))
            self.assertEqual(c.solver.get_parent(f"end_{i}"), f"root_{i}")
            torch.testing.assert_close(results[2 * i + 1].gc, results[1].gc)
            self.assertLess(text.index(f"task=root_{i}"), text.index(f"task=end_{i}"))
        for result in results:
            matches = re.findall(
                rf"\[task={result.name} worker=([1-4]) device=cpu\] (started|finished)",
                text,
            )
            self.assertEqual([event for _, event in matches], ["started", "finished"])
            self.assertEqual(matches[0][0], matches[1][0])
        counts = re.findall(r"\[worker=[1-4] device=cpu\] tasks=(\d+) busy_s=", text)
        self.assertEqual(len(counts), 4)
        self.assertEqual(sum(map(int, counts)), 8)

    def test_multistep_callback(self):
        c = model()
        c.solver.add_step(
            fe.WorkCondition("second", {"load": fe.PressureParameters(0.02)})
        )
        first, _ = c.solve()
        design = c.assembly.get_part("P").nodes
        analyzer = c.sensitivity_analyzer

        def combined(states):
            return states["second"].gc[0] - rotation(states)

        gradient = analyzer.get_sensitivity(
            ["second", "pressure"], design, apply_design, combined
        )
        one = analyzer.get_sensitivity("pressure", design, apply_design, rotation)
        two = analyzer.get_sensitivity(
            "second", design, apply_design, lambda states: states["second"].gc[0]
        )
        torch.testing.assert_close(gradient, two - one)
        assembly = c.assembly
        part = assembly.get_part("P")
        original = part.nodes.clone()
        updated = original.clone()
        updated[-1, 2] += 0.02
        part.parameters = fe.PartParameters(updated)
        result = c.solver.solve(assembly)[0]
        self.assertNotEqual(first.gc.item(), result.gc.item())
        torch.testing.assert_close(c.definition.parts["P"].parameters.nodes, original)

    def test_bad_inputs(self):
        c = model()
        with self.assertRaises(ValueError):
            c.definition.add_load(fe.PressureDefinition("ins", "face"), "load")
        with self.assertRaises(TypeError):
            c.build_assembly().get_load("load").set_parameters(
                fe.MomentParameters([0, 0, 0])
            )
        with self.assertRaises(TypeError):
            fe.C3D4Definition(
                [1],
                [[0, 1, 2, 3.5]],
                fe.LinearElasticDefinition(fe.LinearElasticParameters(2, 0.25)),
            )


if __name__ == "__main__":
    unittest.main()
