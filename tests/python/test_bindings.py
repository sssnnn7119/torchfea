"""Public ctypes API regression tests on a tetrahedron with one free rotation."""

import logging
import re
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import torch
import torchfea as fe


def model(height=1.0, order=1):
    c = fe.FEAController(options=fe.StaticOptions(tolerance=1e-12))
    d = c.definition
    part = fe.PartDefinition(
        fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, height]]), order
    )
    mat = fe.materials.NeoHookeanDefinition(fe.NeoHookeanParameters(0.45, 2 / 0.444444))
    part.add_element(fe.elements.C3D4Definition([[0, 1, 2, 3]], mat), "solid")
    part.add_node_set([0, 1, 2], "base")
    part.add_node_set([3], "tip")
    part.add_surface(fe.SurfaceDefinition([("solid", [0], 2)]), "face")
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


def apply_design(definition, nodes):
    """Attach the nodal design graph to the analyzed definition."""
    definition.get_part("P").parameters = fe.PartParameters(nodes)


def rotation(states):
    state = states["pressure"]
    assembly = state.apply()
    offset, _ = assembly.get_rgc_slice("rp")
    return assembly.gc_to_rgc(state.gc)[offset + 4]


def norm_squared(states):
    return states["pressure"].jacobian["load"].square().sum()


def objectives(height):
    controller = model(height)
    result = controller.solve()[0]
    analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])
    jacobian = analyzer.get_jacobian("pressure")["pressure"]["load"]
    return torch.stack((result.gc[0], jacobian.square().sum()))


class Bindings(unittest.TestCase):
    def test_material_snapshot(self):
        """Read all fields once without sharing storage or losing the design graph."""
        controller = model()
        mu = torch.tensor(0.45, dtype=torch.float64, requires_grad=True)
        definition = controller.definition.get_part("P").get_element("solid").material
        definition.parameters = fe.NeoHookeanParameters(mu, 4.0)
        assembly = controller.initialize()
        law = assembly.get_part("P").get_element("solid").get_material()
        definition.parameters.kappa.fill_(9.0)
        self.assertFalse(hasattr(law, "set_parameters"))
        snapshot = law.get_parameters()
        self.assertEqual(torch.autograd.grad(snapshot.mu, mu)[0].item(), 1.0)
        snapshot.kappa.zero_()
        self.assertEqual(law.get_parameters().kappa.item(), 4.0)

    def test_placed_quadratic_coupling(self):
        """Compare a placed edge and its promoted midpoint with direct kinematics."""
        controller = model(order=2)
        sets = controller.definition.parts["P"].node_sets
        sets["base"] = torch.tensor([0, 2])
        sets["tip"] = torch.tensor([1, 3])
        part = controller.definition.get_part("P")
        nodes = part.parameters.nodes.detach().clone().requires_grad_()
        translation = torch.tensor(
            [0.1, 0.2, -0.3], dtype=torch.float64, requires_grad=True
        )
        rotation = torch.tensor(
            [0.3, -0.1, 0.2], dtype=torch.float64, requires_grad=True
        )
        point = torch.tensor([0.4, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
        part.parameters = fe.PartParameters(nodes)
        controller.definition.get_instance("ins").parameters = fe.InstanceParameters(
            translation, rotation
        )
        controller.definition.get_reference_point(
            "rp"
        ).parameters = fe.ReferencePointParameters(point)
        assembly = controller.initialize()
        gc = assembly.get_initial_gc() + 0.2
        direct = assembly.gc_to_rgc(gc)
        assembly.prepare()
        prepared_model = assembly
        self.assertEqual(assembly.get_constraint("tie").get_output_dofs().numel(), 9)
        cached = prepared_model.gc_to_rgc(gc)
        torch.testing.assert_close(cached, direct)
        inputs = (nodes, translation, rotation, point)
        expected = torch.autograd.grad(direct.square().sum(), inputs, retain_graph=True)
        actual = torch.autograd.grad(cached.square().sum(), inputs)
        for value, reference in zip(actual, expected, strict=True):
            self.assertGreater(reference.norm().item(), 0)
            torch.testing.assert_close(value, reference)

    def test_node_set_names(self):
        part = model().definition.parts["P"]
        self.assertEqual(part.add_node_set([0], "NodeSet_0"), "NodeSet_0")
        name = part.add_node_set([1, 2])
        self.assertEqual(name, "NodeSet_1")
        self.assertEqual(part.node_sets[name].tolist(), [1, 2])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            part.add_node_set([3], name)
        self.assertEqual(part.node_sets[name].tolist(), [1, 2])

    def test_invalid_inp_node_labels(self):
        """Both import paths must reject nonpositive or repeated part node labels."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "part.inp"
            for label in (0, 1):
                path.write_text(
                    f"*Part, name=P\n*Node\n1,0,0,0\n{label},0,0,1\n*End Part\n"
                )
                deck = fe.FeaInp.from_inp(path)
                with self.assertRaisesRegex(ValueError, "node label"):
                    deck.to_part("P")
                with self.assertRaisesRegex(ValueError, "node label"):
                    deck.to_controller()

    def test_import_named_part(self):
        source = model()
        deck = fe.FeaInp.from_controller(source)
        with self.assertRaisesRegex(KeyError, "Missing"):
            deck.to_part("Missing")
        part = deck.to_part("P")
        self.assertIsInstance(part, fe.PartDefinition)
        self.assertEqual(part.node_sets["tip"].tolist(), [3])
        self.assertEqual(part.surfaces["face"].groups[0][2], 2)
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

    def test_prepared_model(self):
        controller = model()
        assembly = controller.initialize()
        part = assembly.get_part("P")
        self.assertIs(part.get_parent(), assembly)
        self.assertEqual(assembly.get_num_gc_dofs(), 1)
        self.assertEqual(assembly.get_num_rgc_dofs(), 18)
        self.assertEqual(assembly.get_free_rgc_indices().tolist(), [16])
        self.assertEqual(assembly.get_rgc_slice("ins"), (0, 12))
        instance = assembly.get_instance("ins")
        self.assertEqual(instance.get_num_rgc_dofs(), 12)
        self.assertEqual(assembly.get_reference_point("rp").get_rgc_slice(), (12, 18))
        for component in (
            assembly.get_load("load"),
            assembly.get_constraint("tie"),
            assembly.get_boundary("fixed"),
        ):
            self.assertEqual(component.get_rgc_slice(), (18, 18))
            self.assertEqual(component.get_num_rgc_dofs(), 0)
        tie = assembly.get_constraint("tie")
        self.assertEqual(tie.get_input_dofs().tolist(), list(range(12, 18)))
        self.assertEqual(tie.get_output_dofs().tolist(), [9, 10, 11])
        fixed = assembly.get_boundary("fixed")
        self.assertEqual(fixed.get_output_dofs().tolist(), list(range(9)))
        expected = torch.arange(12).reshape(1, 4, 3)
        local = part.get_element("solid").get_local_rgc_indices()
        torch.testing.assert_close(local, expected)
        local.zero_()
        torch.testing.assert_close(instance.get_element_rgc_indices("solid"), expected)
        torch.testing.assert_close(
            instance.get_element_gc_indices("solid"), torch.full_like(expected, -1)
        )
        self.assertEqual(assembly.get_initial_gc().tolist(), [0.0])
        gc = torch.tensor([0.21], dtype=torch.float64)
        rgc = assembly.gc_to_rgc(gc)
        nodes = assembly.get_instance("ins").nodes
        self.assertFalse(hasattr(assembly, "get_runtime"))
        self.assertFalse(hasattr(part, "get_runtime"))
        assembly.prepare()
        prepared_model = assembly
        torch.testing.assert_close(rgc, prepared_model.gc_to_rgc(gc))
        torch.testing.assert_close(nodes, prepared_model.get_instance("ins").nodes)
        self.assertEqual(prepared_model.get_num_rgc_dofs(), 18)
        self.assertEqual(prepared_model.get_num_gc_dofs(), 1)
        self.assertEqual(prepared_model.get_free_rgc_indices().tolist(), [16])
        self.assertEqual(
            prepared_model.get_instance("ins").get_rgc_slice(), instance.get_rgc_slice()
        )
        self.assertEqual(
            prepared_model.get_reference_point("rp").get_rgc_slice(),
            assembly.get_rgc_slice("rp"),
        )
        self.assertEqual(
            prepared_model.get_load("load").get_rgc_slice(),
            assembly.get_load("load").get_rgc_slice(),
        )
        self.assertEqual(
            prepared_model.get_constraint("tie").get_rgc_slice(), tie.get_rgc_slice()
        )
        self.assertEqual(
            prepared_model.get_boundary("fixed").get_rgc_slice(), fixed.get_rgc_slice()
        )
        self.assertEqual(part.get_element("solid").get_local_rgc_indices().numel(), 12)
        self.assertEqual(
            assembly.get_constraint("tie").get_output_dofs().tolist(),
            [9, 10, 11],
        )
        self.assertIsInstance(assembly.get_boundary("fixed"), fe.BoundaryCondition)
        element = part.get_element("solid")
        self.assertIsInstance(element, fe.C3D4)
        self.assertIsInstance(element.material, fe.NeoHookean)
        self.assertAlmostEqual(element.material.mu.item(), 0.45)
        self.assertEqual(element.get_num_elements(), 1)
        load = assembly.get_load("load")
        self.assertIsInstance(load, fe.loads.BaseLoad)
        for provider in (instance, element, load):
            self.assertIsInstance(provider, fe.EnergyProvider)
        self.assertNotIsInstance(part, fe.EnergyProvider)
        self.assertFalse(hasattr(load, "parameters"))
        self.assertFalse(hasattr(load, "set_parameters"))
        with self.assertRaises(AttributeError):
            load.parameters = fe.Pressure.Parameters(0.02)
        prepared_model.apply(
            None, fe.WorkCondition("other", {"load": fe.Pressure.Parameters(0.02)})
        )
        self.assertAlmostEqual(load.get_parameter_values().item(), 0.02)
        prepared_model.apply(None, controller.solver.get_step("pressure"))
        self.assertAlmostEqual(load.get_parameter_values().item(), 0.01)
        gc = prepared_model.get_initial_gc()
        system = prepared_model.assemble_rgc_system(gc)
        torch.testing.assert_close(system.force, prepared_model.assemble_rgc_force(gc))
        self.assertEqual(system.stiffness.shape, (18, 18))
        self.assertEqual(prepared_model.assemble_gc_system(gc).stiffness.shape, (1, 1))
        assembly.prepare()
        self.assertEqual(assembly.get_num_gc_dofs(), 1)
        controller.initialize()
        with self.assertRaises(ReferenceError):
            part.get_nodes()

    def test_fixed_node_count(self):
        for order in (1, 2):
            controller = model(order=order)
            assembly = controller.initialize()
            part = assembly.get_part("P")
            original = part.nodes
            count = assembly.get_num_rgc_dofs()
            larger = torch.cat((original, original[:1] + 2))
            with self.assertRaises(AttributeError):
                part.parameters = fe.PartParameters(larger)
            torch.testing.assert_close(part.nodes, original)
            self.assertEqual(assembly.get_num_rgc_dofs(), count)
            controller.definition.parts["P"].parameters = fe.PartParameters(larger)
            replacement = controller.initialize()
            self.assertEqual(replacement.get_num_rgc_dofs(), count + 3)
            torch.testing.assert_close(replacement.get_part("P").nodes, larger)

    def test_partial_element_numbering(self):
        controller = model()
        controller.definition.delete_constraint("tie")
        assembly = controller.initialize()
        instance = assembly.get_instance("ins")
        expected = torch.tensor([-1] * 9 + [0, 1, 2]).reshape(1, 4, 3)
        indices = instance.get_element_gc_indices("solid")
        torch.testing.assert_close(indices, expected)
        indices.zero_()
        torch.testing.assert_close(instance.get_element_gc_indices("solid"), expected)
        self.assertEqual(assembly.get_num_gc_dofs(), 3)

    def test_promoted_mesh_and_graph(self):
        controller = model(order=2)
        leaf = controller.definition.get_part("P").parameters.nodes.requires_grad_()
        assembly = controller.initialize()
        part = assembly.get_part("P")
        element = part.get_element("solid")
        instance = assembly.get_instance("ins")
        self.assertEqual(instance.get_num_rgc_dofs(), 30)
        self.assertEqual(assembly.get_num_rgc_dofs(), 36)
        self.assertEqual(instance.get_element_rgc_indices("solid").shape, (1, 10, 3))
        points = element.get_gaussian_points()
        self.assertEqual(points.shape, (1, 4, 3))
        assembly.prepare()
        prepared = element
        torch.testing.assert_close(prepared.get_gaussian_points(), points)
        torch.testing.assert_close(
            torch.autograd.grad(points.sum(), leaf, retain_graph=True)[0],
            torch.ones_like(leaf),
        )
        torch.testing.assert_close(
            prepared.get_shape_functions()
            @ part.get_reference_nodes()[element.definition.elems],
            points,
        )
        self.assertEqual(part.nodes.shape, (4, 3))
        self.assertIsInstance(part.get_element("solid"), fe.C3D10)
        self.assertEqual(part.get_element("solid").definition.elems.shape, (1, 10))
        nodes = part.get_reference_nodes()
        self.assertEqual(nodes.shape, (10, 3))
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
            self.assertEqual(
                restored.solver.options.tolerance, c.solver.options.tolerance
            )
            self.assertFalse(restored.has_assembly())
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

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_offline_sensitivity(self):
        """Replay a saved equilibrium using only the definition and its result."""
        c = model()
        result = c.solve()[0]
        design = c.definition.get_part("P").parameters.nodes
        reference = fe.StaticSensitivityAnalyzer(c.definition, [result])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.tfea"
            result_path = Path(directory) / "pressure.tres"
            result.save(result_path)
            with ZipFile(result_path) as archive:
                self.assertEqual(archive.read("format"), b"TorchFEA.StaticResult.2")
            # Archive the same mesh with a different job and a different target.
            c.solver.get_step("pressure").set_load_parameters(
                "load", fe.PressureParameters(0.2)
            )
            c.solver.options.maximum_iteration = 0
            c.save_model(model_path)
            restored = fe.load_model(model_path)
            saved = fe.StaticResult.load(result_path)

        self.assertEqual(result.model_hash, saved.model_hash)
        self.assertEqual(saved.model_hash, restored.definition.get_model_hash())
        self.assertAlmostEqual(
            saved.work_condition.load_parameters["load"].pressure.item(), 0.01
        )
        analyzer = fe.StaticSensitivityAnalyzer(restored.definition, [saved])
        del saved
        torch.testing.assert_close(
            analyzer.get_jacobian("pressure"), reference.get_jacobian("pressure")
        )
        torch.testing.assert_close(
            analyzer.get_sensitivity("pressure", design, apply_design, rotation),
            reference.get_sensitivity("pressure", design, apply_design, rotation),
        )
        torch.testing.assert_close(
            analyzer.get_jacobian_sensitivity(
                "pressure", "load", design, apply_design, norm_squared
            ),
            reference.get_jacobian_sensitivity(
                "pressure", "load", design, apply_design, norm_squared
            ),
        )
        self.assertFalse(restored.has_assembly())
        self.assertEqual(restored.solver.get_results(), [])
        restored.definition.get_part("P").parameters.nodes[3, 2] += 0.1
        with self.assertRaisesRegex(RuntimeError, "model hash"):
            fe.StaticSensitivityAnalyzer(restored.definition, [result]).get_jacobian(
                "pressure"
            )

    def test_stopped_child_has_no_output(self):
        """A failed step and its skipped children keep only their status."""
        c = model()
        parent = c.solve()[0]
        c.solver.add_step(
            fe.WorkCondition("child", {"load": fe.PressureParameters(0.02)}),
            parent="pressure",
        )
        c.solver.add_step(
            fe.WorkCondition("skipped", {"load": fe.PressureParameters(0.03)}),
            parent="child",
        )
        c.solver.options.maximum_iteration = 0
        c.solver.options.maximum_cutbacks = 1
        c.solver.set_initial_guess({"pressure": parent.gc})
        first, stopped, skipped = c.solve()
        self.assertTrue(first.converged)
        for result in (first, stopped, skipped):
            self.assertFalse(hasattr(result, "factor"))
        with tempfile.TemporaryDirectory() as directory:
            for result in (stopped, skipped):
                self.assertFalse(result.converged)
                self.assertIsNone(result.gc)
                path = Path(directory) / f"{result.name}.tres"
                result.save(path)
                self.assertFalse(path.exists())
        self.assertTrue(c.solver.get_result("pressure").converged)

    def test_load_parameters_belong_to_solver(self):
        """Changing a child target changes only the solver member of the model archive."""
        c = model()
        step = fe.WorkCondition("hold", {"load": fe.PressureParameters(0.01)})
        c.solver.add_step(step, parent="pressure")
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory) / "before.tfea"
            after = Path(directory) / "after.tfea"
            c.save_model(before)
            step.set_load_parameters("load", fe.PressureParameters(0.02))
            c.save_model(after)
            with ZipFile(before) as first, ZipFile(after) as second:
                for archive in (first, second):
                    self.assertCountEqual(
                        archive.namelist(),
                        ["format", "model_hash", "definition", "solver"],
                    )
                    self.assertEqual(archive.read("format"), b"TorchFEA.Model.4")
                self.assertEqual(first.read("model_hash"), second.read("model_hash"))
                self.assertEqual(first.read("definition"), second.read("definition"))
                self.assertNotEqual(first.read("solver"), second.read("solver"))
            restored = fe.load_model(after)

        self.assertEqual(restored.solver.get_parent("hold"), "pressure")
        pressure, hold = restored.solve()
        self.assertTrue(pressure.converged and hold.converged)
        self.assertAlmostEqual(
            pressure.work_condition.load_parameters["load"].pressure.item(), 0.01
        )
        self.assertAlmostEqual(
            hold.work_condition.load_parameters["load"].pressure.item(), 0.02
        )
        self.assertFalse(torch.allclose(pressure.gc, hold.gc))

    def test_unknown_work_condition_load_type(self):
        """An unknown load type in the solver member maps to the C API I/O error."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.tfea"
            bad = Path(directory) / "unknown.tfea"
            model().save_model(path)
            with ZipFile(path) as src, ZipFile(bad, "w") as dst:
                for member in src.namelist():
                    data = src.read(member)
                    if member == "solver":
                        self.assertIn(b"Pressure", data)
                        data = data.replace(b"Pressure", b"Unknown!", 1)
                    dst.writestr(member, data)
            with self.assertRaises(OSError):
                fe.load_model(bad)

    def test_cpu_model_outside_solve(self):
        controller = model()
        controller.solver.options.worker_devices = ("cuda:0",)
        assembly = controller.initialize()
        assembly.prepare()
        prepared_model = assembly
        self.assertEqual(prepared_model.device, torch.device("cpu"))
        with self.assertRaises(TypeError):
            assembly.prepare(["cpu", "cuda:0"])
        self.assertEqual(prepared_model.get_num_gc_dofs(), 1)
        self.assertEqual(assembly.device, torch.device("cpu"))

        controller.solver.options.worker_devices = ("cpu",)
        results = controller.solve()
        controller.solver.options.worker_devices = ("cuda:0",)

        if not fe.sensitivity.is_available():
            return

        def objective(states):
            state = states["pressure"]
            self.assertEqual(state.apply().device, torch.device("cpu"))
            self.assertTrue(state.gc.is_cpu)
            part = state.apply().get_part("P")
            with self.assertRaises(AttributeError):
                part.parameters = part.parameters
            material = part.get_element("solid").get_material()
            with self.assertRaises(AttributeError):
                material.parameters = material.parameters
            self.assertTrue(all(value.is_cpu for value in state.jacobian.values()))
            return rotation(states)

        design = controller.assembly.get_part("P").nodes
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
        jacobian = analyzer.get_jacobian("pressure")["pressure"]["load"]
        self.assertTrue(jacobian.is_cpu)
        gradient = analyzer.get_sensitivity("pressure", design, apply_design, objective)
        combined = analyzer.get_jacobian_sensitivity(
            "pressure", "load", design, apply_design, objective
        )
        torch.testing.assert_close(gradient, combined)
        self.assertTrue(gradient.is_cpu and combined.is_cpu)

    def test_solve_preserves_cpu_model(self):
        controller = model()
        assembly = controller.initialize()
        assembly.prepare()
        before = assembly.get_part("P").get_element("solid").get_weights()
        result = controller.solve()[0]
        part = assembly.get_part("P")
        torch.testing.assert_close(before, part.get_element("solid").get_weights())
        for component in (
            assembly,
            part,
            part.get_element("solid"),
            assembly.get_load("load"),
        ):
            self.assertEqual(component.device, torch.device("cpu"))

        repeated = controller.solve()[0]
        self.assertIs(assembly, controller.assembly)
        self.assertEqual(assembly.gc_to_rgc(repeated.gc).numel(), 18)
        torch.testing.assert_close(result.gc, repeated.gc)
        if fe.sensitivity.is_available():
            analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [repeated])
            analyzer.get_jacobian("pressure")
        controller.assembly.prepare()
        self.assertEqual(controller.assembly.get_num_gc_dofs(), result.gc.numel())

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_sensitivity(self):
        c = model()
        analyzer = fe.StaticSensitivityAnalyzer(c.definition, c.solve())
        design = c.definition.get_part("P").parameters.nodes
        grad = analyzer.get_sensitivity(["pressure"], design, apply_design, rotation)
        jac_grad = analyzer.get_jacobian_sensitivity(
            "pressure", "load", design, apply_design, norm_squared
        )
        h = 1e-5
        finite = (objectives(1 + h) - objectives(1 - h)) / (2 * h)
        torch.testing.assert_close(
            torch.stack((grad[3, 2], jac_grad[3, 2])), finite, rtol=1e-5, atol=1e-8
        )

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_callback_lifetime_and_errors(self):
        c = model()
        analyzer = fe.StaticSensitivityAnalyzer(c.definition, c.solve())
        design = c.definition.get_part("P").parameters.nodes

        def rebuild_controller(states):
            c.initialize()
            return rotation(states)

        # The analyzer retains its own equilibrium throughout a controller rebuild.
        gradient = analyzer.get_sensitivity(
            "pressure", design, apply_design, rebuild_controller
        )
        self.assertTrue(gradient.isfinite().all())
        self.assertEqual(c.solver.get_results(), [])
        captured = []

        def fail(states):
            captured.append(states["pressure"].apply())
            captured[0].get_part("P").definition.delete_element("solid")
            raise ValueError("invalid objective")

        with self.assertRaisesRegex(ValueError, "invalid objective"):
            analyzer.get_sensitivity("pressure", design, apply_design, fail)
        with self.assertRaises(ReferenceError):
            captured[0].get_num_gc_dofs()
        self.assertFalse(c.assembly.get_part("P").nodes.requires_grad)
        self.assertIn("solid", c.assembly.get_part("P").definition.elements)

    def test_load_parameter_packing(self):
        """Native packing must isolate tensor inputs and accept reassigned scalar fields."""
        controller = model()
        assembly = controller.initialize()
        assembly.prepare()
        prepared_model = assembly
        load = assembly.get_load("load")
        value = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
        params = fe.PressureParameters(value)
        step = fe.WorkCondition("test", {"load": params})
        prepared_model.apply(None, step)
        with torch.no_grad():
            params.pressure.zero_()
        packed = load.get_parameter_values()
        self.assertEqual(packed.item(), 0.01)
        self.assertEqual(torch.autograd.grad(packed.sum(), value)[0].item(), 1.0)
        params.pressure = 0.02
        prepared_model.apply(None, step)
        self.assertEqual(load.get_parameter_values().item(), 0.02)

    def test_spring_rp_point_parameter_order(self):
        """Keep the anchor in the final three Jacobian columns for either length mode."""
        controller = model()
        controller.definition.add_load(fe.SpringRpPointDefinition("rp"), "spring")
        step = controller.solver.get_step("pressure")
        point = [1.0, 2.0, 3.0]
        assembly = controller.initialize()
        assembly.prepare()
        spring = assembly.get_load("spring")
        for length, expected in (
            (0.4, [5.0, 0.4, *point]),
            (None, [5.0, *point]),
            (0.0, [5.0, 0.0, *point]),
        ):
            with self.subTest(length=length):
                step.set_load_parameters(
                    "spring", fe.SpringRpPointParameters(5.0, length, point)
                )
                assembly.apply(None, step)
                self.assertEqual(spring.get_parameter_values().tolist(), expected)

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
                fe.SpringRpPointParameters(1.0, 0.4, direction),
            ),
            (
                fe.SphericalJointDefinition("rp", "other"),
                fe.SphericalJointParameters(1.0, direction),
            ),
            (
                fe.SingleDoFJointDefinition("rp", "other"),
                fe.SingleDoFJointParameters(1.0, direction, [0, 1, 0, 0, 0, 0]),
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
        # Four configured workers share one device entry, including indexed CPU aliases.
        c.solver = fe.StaticImplicitSolver(
            worker_devices=["cpu", "cpu:0", "cpu", "cpu:0"]
        )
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

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_spring_jacobian_design_graph(self):
        """Keep inferred lengths on the design graph and count only supplied parameters."""

        def analyze(x, anchored):
            definition = fe.AssemblyDefinition()
            for name, xyz in (("r", [0.0, 0.0, 0.0]), ("s", [x, 0.5, 0.0])):
                definition.add_reference_point(
                    fe.ReferencePointDefinition(fe.ReferencePointParameters(xyz)), name
                )
            definition.add_boundary(fe.BoundaryConditionRpDefinition("r"), "fixed")
            definition.add_boundary(
                fe.BoundaryConditionRpDefinition("s", [1, 2]), "guide"
            )
            if anchored:
                definition.add_load(fe.SpringRpPointDefinition("s"), "spring")
                spring = fe.SpringRpPointParameters(5.0, None, [0.0, 0.0, 0.0])
            else:
                definition.add_load(fe.SpringRpRpDefinition("r", "s"), "spring")
                spring = fe.SpringRpRpParameters(5.0)
            definition.add_load(fe.ConcentrateForceDefinition("s"), "force")
            controller = fe.FEAController(definition, fe.StaticOptions(tolerance=1e-12))
            controller.solver.add_step(
                fe.WorkCondition(
                    "pull",
                    {
                        "spring": spring,
                        "force": fe.ConcentrateForceParameters([0.5, 0.0, 0.0]),
                    },
                )
            )
            (result,) = controller.solve()
            self.assertTrue(result.converged)
            return fe.StaticSensitivityAnalyzer(definition, [result])

        def bind(definition, x):
            definition.get_reference_point(
                "s"
            ).parameters = fe.ReferencePointParameters(
                torch.stack([x, x.new_tensor(0.5), x.new_tensor(0.0)])
            )

        x = torch.tensor(1.0, dtype=torch.double)
        h = 1e-4
        for anchored in (False, True):
            with self.subTest(anchored=anchored):
                analyzer = analyze(1.0, anchored)
                plus, minus = [
                    analyze(value, anchored).get_jacobian("pull")["pull"]
                    for value in (1.0 + h, 1.0 - h)
                ]
                self.assertEqual(plus["spring"].shape, (1, 4 if anchored else 1))
                for name in ("spring", "force"):
                    expected = (plus[name][0, 0] - minus[name][0, 0]) / (2 * h)
                    for loads in ([name], ["force", "spring"]):
                        actual = analyzer.get_jacobian_sensitivity(
                            "pull",
                            loads,
                            x,
                            bind,
                            lambda states, key=name: states["pull"].jacobian[key][0, 0],
                        )
                        torch.testing.assert_close(
                            actual, expected, atol=1.0e-8, rtol=1.0e-6
                        )

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_multistep_callback(self):
        c = model()
        c.solver.add_step(
            fe.WorkCondition("second", {"load": fe.PressureParameters(0.02)})
        )
        first, second = c.solve()
        design = c.definition.get_part("P").parameters.nodes
        analyzer = fe.StaticSensitivityAnalyzer(c.definition, [first, second])

        def combined(states):
            assembly = states["pressure"].apply()
            load = assembly.get_load("load")
            self.assertAlmostEqual(load.get_parameter_values().item(), 0.01)
            self.assertIs(states["second"].apply(), assembly)
            self.assertAlmostEqual(load.get_parameter_values().item(), 0.02)
            self.assertIs(states["pressure"].apply(), assembly)
            self.assertAlmostEqual(load.get_parameter_values().item(), 0.01)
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
        c.definition.get_part("P").parameters = fe.PartParameters(updated)
        torch.testing.assert_close(part.nodes, original)
        torch.testing.assert_close(c.solve()[0].gc, first.gc)
        c.initialize()
        result = c.solve()[0]
        self.assertNotEqual(first.gc.item(), result.gc.item())

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_frozen_model_sensitivity(self):
        """A definition edit takes effect only when the controller builds a new assembly."""
        controller = model()
        assembly = controller.initialize()
        part = assembly.get_part("P")
        material = part.get_element("solid").material
        original = controller.solve()[0]
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [original])
        expected = analyzer.get_jacobian("pressure")["pressure"]["load"]
        assembly.prepare()
        assembly.apply(
            None, fe.WorkCondition("other", {"load": fe.PressureParameters(0.7)})
        )
        law = controller.definition.get_part("P").get_element("solid").material
        law.parameters = fe.NeoHookeanParameters(0.61, 4.5)
        self.assertEqual(material.parameters.mu.item(), 0.45)
        self.assertEqual(controller.solve()[0].model_hash, original.model_hash)
        self.assertEqual(assembly.definition.get_model_hash(), original.model_hash)
        with self.assertRaisesRegex(RuntimeError, "model hash"):
            fe.StaticSensitivityAnalyzer(controller.definition, [original])
        updated_model = controller.initialize()
        self.assertIsNot(updated_model, assembly)
        result = controller.solve()[0]
        self.assertTrue(result.converged)
        self.assertNotEqual(original.model_hash, result.model_hash)
        self.assertEqual(result.model_hash, controller.definition.get_model_hash())
        torch.testing.assert_close(
            analyzer.get_jacobian("pressure")["pressure"]["load"], expected
        )
        updated = fe.StaticSensitivityAnalyzer(controller.definition, [result])
        nodes = updated_model.get_part("P").nodes
        gradient = updated.get_sensitivity("pressure", nodes, apply_design, rotation)
        self.assertTrue(gradient.isfinite().all())

    def test_solver_ownership(self):
        """Assigning a solver transfers the configuration into independent controller storage."""
        first = model()
        result = first.solve()[0]
        other = model(1.1)
        other.set_solver(first.solver)
        self.assertIsNot(first.solver, other.solver)
        self.assertFalse(other.solver.get_results())
        other.initialize()
        self.assertIs(first.solver.get_result("pressure"), result)
        other.solver.options.tolerance = 0.1
        other.solver.get_step("pressure").set_load_parameters(
            "load", fe.PressureParameters(0.3)
        )
        self.assertNotEqual(
            first.solver.options.tolerance, other.solver.options.tolerance
        )
        self.assertAlmostEqual(
            first.solver.get_step("pressure").load_parameters["load"].pressure.item(),
            0.01,
        )
        other.solver = first.solver
        self.assertFalse(other.solver.get_results())
        self.assertNotEqual(other.solve()[0].model_hash, result.model_hash)
        self.assertIs(first.solver.get_result("pressure"), result)

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_local_design_parameters(self):
        controller = model()
        assembly = controller.initialize()
        part = assembly.get_part("P")
        design = part.nodes
        result = controller.solve()[0]
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])
        assembly.prepare()
        assembly.apply(
            None, fe.WorkCondition("other", {"load": fe.PressureParameters(0.7)})
        )
        load = assembly.get_load("load")
        pressure = load.get_parameter_values()
        weights = part.get_element("solid").get_weights()
        assembly.gc_to_rgc(result.gc)
        rgc = assembly.get_rgc()

        def resize(analysis, nodes):
            apply_design(analysis, nodes[:-1])

        with self.assertRaisesRegex(ValueError, "Node index outside"):
            analyzer.get_sensitivity("pressure", design, resize, rotation)

        def bind(analysis, nodes):
            apply_design(analysis, nodes)
            self.assertIsInstance(analysis, fe.AssemblyDefinition)
            self.assertTrue(analysis.get_part("P").parameters.nodes.requires_grad)
            self.assertFalse(part.nodes.requires_grad)

        gradient = analyzer.get_sensitivity("pressure", design, bind, rotation)
        self.assertTrue(gradient.isfinite().all())
        repeated = analyzer.get_sensitivity("pressure", part.nodes, bind, rotation)
        torch.testing.assert_close(repeated, gradient)
        jac_gradient = analyzer.get_jacobian_sensitivity(
            "pressure", "load", design, bind, norm_squared
        )
        self.assertTrue(jac_gradient.isfinite().all())
        self.assertIs(controller.assembly, assembly)
        self.assertFalse(part.nodes.requires_grad)
        torch.testing.assert_close(part.nodes, design)
        torch.testing.assert_close(part.get_reference_nodes(), design)
        torch.testing.assert_close(part.get_element("solid").get_weights(), weights)
        torch.testing.assert_close(load.get_parameter_values(), pressure)
        torch.testing.assert_close(assembly.get_rgc(), rgc)
        torch.testing.assert_close(controller.solve()[0].gc, result.gc)

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_failed_design_write(self):
        controller = model()
        source = controller.definition.get_part("P").parameters.nodes.requires_grad_()
        part = controller.initialize().get_part("P")
        result = controller.solve()[0]
        design = part.nodes.detach()
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [result])

        def fail(analysis, nodes):
            apply_design(analysis, nodes * 2)
            analysis.delete_load("load")
            raise ValueError("design failed")

        with self.assertRaisesRegex(ValueError, "design failed"):
            analyzer.get_sensitivity("pressure", design, fail, rotation)
        self.assertIn("load", controller.assembly.definition.loads)
        torch.testing.assert_close(part.nodes, design)
        analyzer.get_jacobian("pressure")

        def collapse(analysis, nodes):
            apply_design(analysis, nodes * 0)

        with self.assertRaisesRegex(RuntimeError, "model hash"):
            analyzer.get_jacobian_sensitivity(
                "pressure", "load", design, collapse, norm_squared
            )
        torch.testing.assert_close(part.nodes, design)
        torch.testing.assert_close(
            torch.autograd.grad(part.nodes.sum(), source)[0], torch.ones_like(source)
        )
        torch.testing.assert_close(controller.solve()[0].gc, result.gc)

    def test_initial_guess_lifetime(self):
        """Solver guesses are independent of input storage, results and model archives."""
        c = model()
        baseline = c.solve()[0].gc
        c.solver.options.maximum_iteration = 0
        c.solver.options.maximum_cutbacks = 1
        self.assertFalse(c.solve()[0].converged)
        with self.assertRaises(TypeError):
            c.solver.set_initial_guess(baseline)
        initial = baseline.clone()
        c.solver.set_initial_guess({"pressure": initial})
        initial.zero_()
        for _ in range(2):
            result = c.solve()[0]
            self.assertTrue(result.converged)
            torch.testing.assert_close(result.gc, baseline)

        other = model()
        other.set_solver(c.solver)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cold.tfea"
            c.save_model(path)
            self.assertFalse(fe.load_model(path).solve()[0].converged)

        c.solver.set_initial_guess({})
        self.assertFalse(c.solve()[0].converged)
        self.assertTrue(other.solve()[0].converged)

    def test_initial_gc_by_root_name(self):
        c = model()
        c.solver.options.worker_devices = ("cpu", "cpu")
        for name, pressure, parent in (
            ("other", 0.025, None),
            ("child", 0.01, "pressure"),
            ("unloaded", 0.0, None),
        ):
            c.solver.add_step(
                fe.WorkCondition(name, {"load": fe.PressureParameters(pressure)}),
                parent=parent,
            )
        reference = c.solve()
        guesses = {"other": reference[1].gc, "pressure": reference[0].gc}
        # With only one trial, each nonzero load needs its own equilibrium to converge.
        c.solver.options.maximum_iteration = 0
        c.solver.options.maximum_cutbacks = 1
        cold = c.solve()
        self.assertFalse(cold[0].converged)
        self.assertFalse(cold[1].converged)
        self.assertIsNone(cold[2].gc)
        self.assertEqual(cold[3].gc.item(), 0.0)
        c.solver.set_initial_guess(guesses)
        for actual, expected in zip(c.solve(), reference, strict=True):
            self.assertTrue(actual.converged)
            torch.testing.assert_close(actual.gc, expected.gc)
        for name, value, message in (
            ("child", reference[0].gc, "root"),
            ("missing", reference[0].gc, "Unknown"),
            ("pressure", torch.zeros(2, dtype=torch.double), "Invalid"),
            ("pressure", torch.zeros(1, dtype=torch.float32), "Invalid"),
            ("pressure", torch.tensor([float("nan")], dtype=torch.double), "Invalid"),
        ):
            with self.assertRaisesRegex(RuntimeError, message):
                c.solver.set_initial_guess({name: value})
                c.solve()

    def test_hyperelastic_fields_and_tangents(self):
        nodes = torch.cat((torch.zeros(1, 3), torch.eye(3))).double()
        identity = torch.eye(3, dtype=torch.double)
        F = torch.tensor(
            [[1.1, 0.08, 0.06], [0.01, 0.96, -0.07], [0.04, 0.02, 1.03]],
            dtype=torch.double,
            requires_grad=True,
        )
        J = F.det()
        C = F.T @ F * J.pow(-2 / 3)
        I1 = C.trace()
        I2 = (I1.square() - C.square().sum()) / 2
        x = I1 - 3
        volume = 2 * (J - 1).square()
        series = sum(
            c * (I1**i - 3**i) / 9 ** (i - 1)
            for i, c in enumerate(
                (0.5, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750), start=1
            )
        )
        stretches = torch.linalg.eigvalsh(C).sqrt()
        ogden = sum(
            2 * mu / alpha**2 * (stretches.pow(alpha).sum() - 3)
            for mu, alpha in ((0.6, 1.3), (0.2, -1.7))
        )
        abaqus = 0.5 * (J.square() - 1) - J.log()
        cases = (
            (fe.NeoHookeanLnJ, (0.8, 4.0), 0.4 * x + 2 * J.log().square()),
            (fe.MooneyRivlin, (0.3, 0.1, 4.0), 0.3 * x + 0.1 * (I2 - 3) + volume),
            (
                fe.Yeoh,
                (0.4, 0.15, 0.02, 4.0),
                0.4 * x + 0.15 * x**2 + 0.02 * x**3 + volume,
            ),
            (fe.Gent, (0.8, 12.0, 4.0), -4.8 * (1 - x / 12).log() + volume),
            (fe.ArrudaBoyce, (0.8, 9.0, 4.0), 0.8 * series + volume),
            (fe.ArrudaBoyce, (0.8, 9.0, 4.0), 0.8 * series + 2 * abaqus, True),
            (fe.Ogden, ([0.6, 0.2], [1.3, -1.7], 4.0), ogden + volume),
        )
        for law, args, expected, *options in cases:
            with self.subTest(law=law.__name__, abaqus_volume=bool(options)):
                part = fe.PartDefinition(fe.PartParameters(nodes))
                material = law.Definition(law.Parameters(*args), *options)
                part.add_element(fe.C3D4Definition([[0, 1, 2, 3]], material), "solid")
                c = fe.FEAController()
                c.definition.add_part(part, "P")
                c.definition.add_instance(fe.InstanceDefinition("P"), "body")
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "material.tfea"
                    c.save_model(path)
                    c = fe.load_model(path)
                assembly = c.initialize()
                element = assembly.get_part("P").get_element("solid")
                torch.testing.assert_close(
                    element.get_gaussian_points()[0, 0], nodes.mean(0)
                )
                stored = element.material.get_parameters()
                for field, value in vars(material.parameters).items():
                    torch.testing.assert_close(getattr(stored, field), value)
                bulk = torch.tensor(4.0, dtype=torch.double, requires_grad=True)
                c.definition.get_part("P").get_element(
                    "solid"
                ).material.parameters = law.Parameters(*args[:-1], bulk)
                prepared_model = c.initialize()
                prepared_model.prepare()
                block = prepared_model.get_part("P").get_element("solid")
                for field, value in vars(material.parameters).items():
                    torch.testing.assert_close(
                        getattr(block.get_material(), field), value
                    )
                u = nodes @ (F.detach() - identity).T
                torch.testing.assert_close(block.get_deformation_gradient(u)[0, 0], F)
                density = block.get_strain_energy_density(u)
                torch.testing.assert_close(density[0, 0], expected)
                torch.testing.assert_close(
                    (density * block.get_weights()).sum(),
                    prepared_model.total_potential_energy(u.flatten()),
                )
                P = block.get_first_piola_stress(u)[0, 0]
                torch.testing.assert_close(
                    P, torch.autograd.grad(expected, F, retain_graph=True)[0]
                )
                torch.testing.assert_close(
                    torch.autograd.grad(density.sum(), bulk)[0],
                    0.5 * abaqus
                    if options
                    else 0.5 * (J.log() if law is fe.NeoHookeanLnJ else J - 1).square(),
                )
                direction = torch.linspace(-0.2, 0.1, 12, dtype=torch.double).sin()
                for gc in (u.flatten(), torch.zeros_like(direction)):
                    system = prepared_model.assemble_rgc_system(gc)
                    eps = 1.0e-6
                    numeric = (
                        prepared_model.assemble_rgc_force(gc + eps * direction)
                        - prepared_model.assemble_rgc_force(gc - eps * direction)
                    ) / (2 * eps)
                    torch.testing.assert_close(
                        system.stiffness.to_dense() @ direction,
                        numeric,
                        atol=1.0e-8,
                        rtol=1.0e-6,
                    )
                    variable = gc.clone().requires_grad_()
                    force = prepared_model.assemble_rgc_force(variable)
                    derivative = torch.autograd.grad(force @ direction, variable)[0]
                    torch.testing.assert_close(
                        derivative, numeric, atol=1.0e-8, rtol=1.0e-6
                    )

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_ogden_jacobian_sensitivity(self):
        def evaluate(height):
            c = model(height)
            block = c.definition.parts["P"].elements["solid"]
            block.delete_material()
            block.add_material(
                fe.OgdenDefinition(fe.OgdenParameters([0.6, 0.2], [1.3, -1.7], 4.0))
            )
            results = c.solve()
            self.assertTrue(results[0].converged)
            analyzer = fe.StaticSensitivityAnalyzer(c.definition, results)
            jacobian = analyzer.get_jacobian("pressure")["pressure"]["load"]
            return (
                analyzer,
                c.definition.get_part("P").parameters.nodes,
                jacobian.square().sum(),
            )

        analyzer, design, _ = evaluate(1.0)
        gradient = analyzer.get_jacobian_sensitivity(
            "pressure",
            "load",
            design,
            apply_design,
            norm_squared,
        )
        h = 1.0e-4
        finite = (evaluate(1.0 + h)[2] - evaluate(1.0 - h)[2]) / (2 * h)
        torch.testing.assert_close(gradient[3, 2], finite, rtol=1.0e-5, atol=1.0e-8)

    def test_material_superposition_regions_and_graph(self):
        nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
        rows = [[0, 1, 2, 3], [0, 2, 1, 4]]
        elastic = fe.LinearElasticDefinition(fe.LinearElasticParameters(2.0, 0.25))
        rubber = fe.NeoHookeanDefinition(fe.NeoHookeanParameters(0.75, 3.0))

        def build(blocks, order=1):
            part = fe.PartDefinition(fe.PartParameters(nodes), order=order)
            for name, block in blocks.items():
                part.add_element(block, name)
            definition = fe.AssemblyDefinition()
            definition.add_part(part, "P")
            definition.add_instance(fe.InstanceDefinition("P"), "body")
            return fe.FEAController(definition)

        def response(controller):
            controller.initialize().prepare()
            prepared_model = controller.assembly
            gc = torch.linspace(
                0.0, 0.03, prepared_model.get_num_gc_dofs(), dtype=torch.float64
            )
            system = prepared_model.assemble_gc_system(gc)
            torch.testing.assert_close(
                system.force, prepared_model.assemble_gc_force(gc)
            )
            return (
                prepared_model.total_potential_energy(gc),
                system.force,
                system.stiffness.to_dense(),
            )

        block = fe.C3D4Definition(rows)
        with self.assertRaisesRegex(ValueError, "has no material"):
            build({"solid": block}).initialize()
        with self.assertRaises(ValueError):
            block.add_material(elastic, "bad", [2])
        block.add_material(elastic, "matrix")
        block.add_material(rubber, "overlay", [1, 1])
        with self.assertRaises(ValueError):
            block.set_materials(elastic, "overlay", [2])
        self.assertIs(block.get_material("overlay"), rubber)
        self.assertEqual(block.material_element_indices["overlay"].tolist(), [1])
        subject = build({"solid": block})
        expected = build(
            {
                "base": fe.C3D4Definition(rows, elastic),
                "extra": fe.C3D4Definition([rows[1]], rubber),
            }
        )
        for actual, ref in zip(response(subject), response(expected), strict=True):
            torch.testing.assert_close(actual, ref)
        with self.assertRaisesRegex(RuntimeError, "superposed"):
            fe.FeaInp.from_controller(subject)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multi.tfea"
            subject.save_model(path)
            restored = fe.load_model(path)
        for actual, ref in zip(response(restored), response(expected), strict=True):
            torch.testing.assert_close(actual, ref)
        model = restored.assembly.get_part("P").get_element("solid")
        self.assertEqual(
            model.definition.material_element_indices["overlay"].tolist(), [1]
        )
        self.assertIsInstance(model.get_material("matrix"), fe.LinearElastic)
        self.assertAlmostEqual(model.materials["overlay"].mu.item(), 0.75)
        mu = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
        overlay = (
            restored.definition.get_part("P")
            .get_element("solid")
            .get_material("overlay")
        )
        overlay.parameters = fe.NeoHookeanParameters(mu, 3.0)
        prepared_model = restored.initialize()
        prepared_model.prepare()
        gc = torch.linspace(
            0.0, 0.03, prepared_model.get_num_gc_dofs(), dtype=torch.float64
        )
        energy = prepared_model.total_potential_energy(gc)
        gradient = torch.autograd.grad(energy, mu)[0]

        def evaluate(value):
            overlay.parameters = fe.NeoHookeanParameters(value, 3.0)
            restored.initialize().prepare()
            return restored.assembly.total_potential_energy(gc)

        difference = (evaluate(0.75001) - evaluate(0.74999)) / 0.00002
        self.assertGreater(abs(gradient.item()), 1e-8)
        torch.testing.assert_close(gradient, difference, rtol=1e-6, atol=1e-10)
        block.delete_material()
        block.add_material(elastic, "left", [0])
        block.add_material(rubber, "right", [1])
        partitioned = build({"solid": block})
        separate = build(
            {
                "left": fe.C3D4Definition([rows[0]], elastic),
                "right": fe.C3D4Definition([rows[1]], rubber),
            }
        )
        roundtrip = fe.FeaInp.from_controller(partitioned).to_controller()
        for actual, ref, exported in zip(
            response(partitioned), response(separate), response(roundtrip), strict=True
        ):
            torch.testing.assert_close(actual, ref)
            torch.testing.assert_close(exported, ref)
        promoted = (
            build({"solid": block}, 2).initialize().get_part("P").get_element("solid")
        )
        self.assertIsInstance(promoted, fe.C3D10)
        self.assertEqual(
            promoted.definition.material_element_indices["right"].tolist(), [1]
        )

    def test_hyperelastic_inp(self):
        cases = (
            (fe.NeoHookean, (0.8, 4.0), "neo hooke"),
            (fe.NeoHookeanLnJ, (0.8, 4.0), "user, type=COMPRESSIBLE, properties=2"),
            (fe.Gent, (0.8, 12.0, 4.0), "user, type=COMPRESSIBLE, properties=3"),
            (fe.MooneyRivlin, (0.3, 0.1, 4.0), "mooney-rivlin"),
            (fe.Yeoh, (0.4, 0.15, 0.02, 4.0), "yeoh"),
            (fe.Ogden, ([0.6, 0.2, 0.1], [1.3, -1.7, 2.0], 4.0), "ogden, n=3"),
            (fe.ArrudaBoyce, (0.8, 9.0, 4.0), "reduced polynomial, n=5"),
            (fe.ArrudaBoyce, (0.8, 9.0, 4.0), "arruda-boyce"),
        )
        for law, args, keyword in cases:
            with (
                self.subTest(keyword=keyword),
                tempfile.TemporaryDirectory() as directory,
            ):
                controller = model()
                block = controller.definition.parts["P"].elements["solid"]
                block.delete_material()
                original = law.Definition(law.Parameters(*args))
                if keyword == "arruda-boyce":
                    original.abaqus_volume = True
                block.add_material(original)
                path = Path(directory) / "material.inp"
                fe.FeaInp.from_controller(controller).to_inp(path)
                deck = path.read_text()
                self.assertIn("*HYPERELASTIC, " + keyword + "\n", deck)
                recovered = (
                    fe.FeaInp.from_inp(path).to_part("P").elements["C3D4"].material
                )
                self.assertIsInstance(recovered, law.Definition)
                if law is fe.ArrudaBoyce:
                    self.assertEqual(recovered.abaqus_volume, original.abaqus_volume)
                for name, value in vars(original.parameters).items():
                    torch.testing.assert_close(
                        getattr(recovered.parameters, name), value
                    )
                if law is fe.Yeoh:
                    path.write_text(deck.replace(", 0.5, 0, 0", ", 0.5, 0.1, 0"))
                    with self.assertRaisesRegex(
                        (RuntimeError, ValueError), "volume coefficients"
                    ):
                        fe.FeaInp.from_inp(path).to_part("P")

    def test_exterior_faces(self):
        for order in (1, 2):
            with self.subTest(order=order):
                part = fe.PartDefinition(
                    fe.PartParameters(
                        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
                    ),
                    order,
                )
                material = fe.LinearElasticDefinition(
                    fe.LinearElasticParameters(10.0, 0.2)
                )
                part.add_element(fe.C3D4Definition([[0, 1, 2, 3]], material), "upper")
                part.add_element(fe.C3D4Definition([[0, 2, 1, 4]], material), "lower")
                with self.assertRaisesRegex(ValueError, "reserved"):
                    part.add_surface(
                        fe.SurfaceDefinition([("upper", [0], 0)]), "part_extern"
                    )
                c = fe.FEAController()
                c.definition.add_part(part, "P")
                c.definition.add_instance(fe.InstanceDefinition("P"), "body")
                c.definition.add_load(fe.PressureDefinition("body", "part_extern"), "p")
                c.solver.add_step(
                    fe.WorkCondition("step", {"p": fe.PressureParameters(0.01)})
                )
                leaf = part.parameters.nodes.requires_grad_()
                assembly = c.initialize()
                body = assembly.get_part("P")
                self.assertNotIn("part_extern", part.surfaces)
                self.assertEqual(
                    body.get_element("upper").get_surface_nodes()[0],
                    (0, 2, 1) if order == 1 else (0, 2, 1, 6, 5, 4),
                )
                surface = body.get_surface("part_extern")
                self.assertEqual(
                    {(name, face) for name, rows, face in surface.definition.groups},
                    {(name, face) for name in ("upper", "lower") for face in (1, 2, 3)},
                )
                triangles = surface.get_triangle_mesh()
                self.assertEqual(triangles.shape, (6 * order**2, 3))
                self.assertEqual(triangles.dtype, torch.long)
                assembly.prepare()
                prepared_model = body
                torch.testing.assert_close(
                    prepared_model.get_surface("part_extern").get_triangle_mesh(),
                    triangles,
                )
                vertices = prepared_model.get_reference_nodes()[triangles]
                volume = torch.linalg.det(vertices).sum() / 6
                torch.testing.assert_close(volume, vertices.new_tensor(1 / 3))
                derivative = torch.autograd.grad(volume, leaf)[0]
                torch.testing.assert_close(derivative[3, 2], vertices.new_tensor(1 / 6))
                torch.testing.assert_close(
                    derivative[4, 2], vertices.new_tensor(-1 / 6)
                )
                triangles.fill_(-1)
                self.assertTrue((surface.get_triangle_mesh() >= 0).all())
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "surface.inp"
                    fe.FeaInp.from_controller(c).to_inp(path)
                    restored = fe.from_inp(path)
                    self.assertNotIn(
                        "part_extern", restored.definition.parts["P"].surfaces
                    )
                    self.assertEqual(
                        next(iter(restored.definition.loads.values())).surface_name,
                        "part_extern",
                    )
                    skin = (
                        restored.initialize().get_part("P").get_surface("part_extern")
                    )
                    self.assertEqual(skin.get_triangle_mesh().shape, triangles.shape)

    def test_no_unique_faces(self):
        for copies in (2, 3):
            c = model()
            part = c.definition.parts["P"]
            part.elements["solid"] = fe.C3D4Definition(
                [[0, 1, 2, 3]] * copies, part.elements["solid"].material
            )
            body = c.initialize().get_part("P")
            self.assertEqual(
                body.get_surface("part_extern").get_triangle_mesh().shape, (0, 3)
            )

    def test_named_surface_and_inp_numbering(self):
        part = fe.PartDefinition(
            fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
        )
        for name, row in [("upper", [0, 1, 2, 3]), ("lower", [0, 2, 1, 4])]:
            block = fe.C3D4Definition([row])
            block.add_material(
                fe.LinearElasticDefinition(fe.LinearElasticParameters(10.0, 0.2))
            )
            part.add_element(block, name)
        surface = fe.SurfaceDefinition([("upper", [0], 1)])
        surface.add_group("lower", [0], 2)
        part.add_surface(surface, "skin")
        assembly = fe.AssemblyDefinition()
        assembly.add_part(part, "P")
        assembly.add_instance(fe.InstanceDefinition("P"), "body")
        name = assembly.add_load(fe.PressureDefinition("body", "skin"))
        self.assertEqual(name, "Pressure_0")
        source = fe.FEAController(assembly)
        source.solver.add_step(
            fe.WorkCondition("loaded", {name: fe.PressureParameters(0.01)})
        )
        actual = source.initialize().get_part("P").get_surface("skin")
        self.assertIsInstance(actual.parameters, fe.SurfaceParameters)
        source.assembly.prepare()
        self.assertEqual(actual.get_connectivity().tolist(), [[0, 1, 3], [2, 1, 4]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "named.inp"
            fe.FeaInp.from_controller(source).to_inp(path)
            restored = fe.FeaInp.from_inp(path).to_controller()
        restored.initialize().prepare()
        copied = restored.assembly.get_part("P").get_surface("skin")
        torch.testing.assert_close(actual.get_connectivity(), copied.get_connectivity())

    def test_bad_inputs(self):
        c = model()
        with self.assertRaises(ValueError):
            c.definition.add_load(fe.PressureDefinition("ins", "face"), "load")
        assembly = c.initialize()
        assembly.prepare()
        with self.assertRaises(RuntimeError):
            assembly.apply(
                None,
                fe.WorkCondition("wrong", {"load": fe.MomentParameters([0, 0, 0])}),
            )
        with self.assertRaises(TypeError):
            fe.C3D4Definition(
                [[0, 1, 2, 3.5]],
                fe.LinearElasticDefinition(fe.LinearElasticParameters(2, 0.25)),
            )


if __name__ == "__main__":
    unittest.main()
