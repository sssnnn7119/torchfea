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
    def test_node_set_names(self):
        part = model().definition.parts["P"]
        self.assertEqual(part.add_node_set([0], "NodeSet_0"), "NodeSet_0")
        name = part.add_node_set([1, 2])
        self.assertEqual(name, "NodeSet_1")
        self.assertEqual(part.node_sets[name].tolist(), [1, 2])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            part.add_node_set([3], name)
        self.assertEqual(part.node_sets[name].tolist(), [1, 2])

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
        self.assertEqual(runtime.get_free_rgc_indices().tolist(), [16])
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
        element = part.get_element("solid")
        points = element.get_gaussian_points()
        self.assertEqual(points.shape, (1, 4, 3))
        assembly.build_runtimes()
        prepared = element.get_runtime()
        torch.testing.assert_close(prepared.get_gaussian_points(), points)
        torch.testing.assert_close(
            torch.autograd.grad(points.sum(), leaf, retain_graph=True)[0],
            torch.ones_like(leaf),
        )
        torch.testing.assert_close(
            prepared.get_shape_functions() @ part.get_runtime().nodes[element.definition.elems],
            points,
        )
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
        cold = c.solve({})
        self.assertFalse(cold[0].converged)
        self.assertFalse(cold[1].converged)
        self.assertIsNone(cold[2].gc)
        self.assertEqual(cold[3].gc.item(), 0.0)
        for results in (c.solve(guesses), c.solver.solve(c.assembly, guesses)):
            for actual, expected in zip(results, reference):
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
                c.solve({name: value})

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
                assembly = c.build_assembly()
                element = assembly.get_part("P").get_element("solid")
                torch.testing.assert_close(
                    element.get_gaussian_points()[0, 0], nodes.mean(0)
                )
                stored = element.material.get_parameters()
                for field, value in vars(material.parameters).items():
                    torch.testing.assert_close(getattr(stored, field), value)
                bulk = torch.tensor(4.0, dtype=torch.double, requires_grad=True)
                element.material.set_parameters(law.Parameters(*args[:-1], bulk))
                assembly.build_runtimes()
                runtime = assembly.get_runtime()
                block = element.get_runtime()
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
                    runtime.total_potential_energy(u.flatten()),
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
                    system = runtime.assemble_rgc_system(gc)
                    eps = 1.0e-6
                    numeric = (
                        runtime.assemble_rgc_force(gc + eps * direction)
                        - runtime.assemble_rgc_force(gc - eps * direction)
                    ) / (2 * eps)
                    torch.testing.assert_close(
                        system.stiffness.to_dense() @ direction,
                        numeric,
                        atol=1.0e-8,
                        rtol=1.0e-6,
                    )
                    variable = gc.clone().requires_grad_()
                    force = runtime.assemble_rgc_force(variable)
                    derivative = torch.autograd.grad(force @ direction, variable)[0]
                    torch.testing.assert_close(
                        derivative, numeric, atol=1.0e-8, rtol=1.0e-6
                    )

    def test_ogden_jacobian_sensitivity(self):
        def evaluate(height):
            c = model(height)
            block = c.definition.parts["P"].elements["solid"]
            block.delete_material()
            block.add_material(
                fe.OgdenDefinition(fe.OgdenParameters([0.6, 0.2], [1.3, -1.7], 4.0))
            )
            self.assertTrue(c.solve()[0].converged)
            jacobian = c.sensitivity_analyzer.get_jacobian("pressure")["pressure"][
                "load"
            ]
            return c, jacobian.square().sum()

        c, _ = evaluate(1.0)
        gradient = c.sensitivity_analyzer.get_jacobian_sensitivity(
            "pressure",
            "load",
            c.assembly.get_part("P").nodes,
            apply_design,
            norm_squared,
        )
        h = 1.0e-4
        finite = (evaluate(1.0 + h)[1] - evaluate(1.0 - h)[1]) / (2 * h)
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
            runtime = controller.initialize().get_runtime()
            gc = torch.linspace(
                0.0, 0.03, runtime.get_num_gc_dofs(), dtype=torch.float64
            )
            system = runtime.assemble_gc_system(gc)
            torch.testing.assert_close(system.force, runtime.assemble_gc_force(gc))
            return (
                runtime.total_potential_energy(gc),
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
        self.assertAlmostEqual(model.materials["overlay"].get_runtime().mu.item(), 0.75)
        mu = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
        model.get_material("overlay").parameters = fe.NeoHookeanParameters(mu, 3.0)
        restored.assembly.build_runtimes()
        runtime = restored.assembly.get_runtime()
        gc = torch.linspace(0.0, 0.03, runtime.get_num_gc_dofs(), dtype=torch.float64)
        energy = runtime.total_potential_energy(gc)
        gradient = torch.autograd.grad(energy, mu)[0]

        def evaluate(value):
            model.get_material("overlay").parameters = fe.NeoHookeanParameters(
                value, 3.0
            )
            restored.assembly.build_runtimes()
            return restored.assembly.get_runtime().total_potential_energy(gc)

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
                assembly = c.build_assembly()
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
                leaf = body.nodes.detach().requires_grad_()
                body.set_parameters(fe.PartParameters(leaf))
                triangles = surface.get_triangle_mesh()
                self.assertEqual(triangles.shape, (6 * order**2, 3))
                self.assertEqual(triangles.dtype, torch.long)
                assembly.build_runtimes()
                runtime = body.get_runtime()
                torch.testing.assert_close(
                    runtime.get_surface("part_extern").get_triangle_mesh(), triangles
                )
                vertices = runtime.nodes[triangles]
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
        source.solver.add_step(fe.WorkCondition("loaded", {name: fe.PressureParameters(.01)}))
        actual = source.initialize().get_part("P").get_surface("skin")
        self.assertIsInstance(actual.parameters, fe.SurfaceParameters)
        self.assertEqual(
            actual.get_runtime().get_connectivity().tolist(), [[0, 1, 3], [2, 1, 4]]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "named.inp"
            fe.FeaInp.from_controller(source).to_inp(path)
            restored = fe.FeaInp.from_inp(path).to_controller()
        copied = restored.initialize().get_runtime().get_part("P").get_surface("skin")
        torch.testing.assert_close(
            actual.get_runtime().get_connectivity(), copied.get_connectivity()
        )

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
                [[0, 1, 2, 3.5]],
                fe.LinearElasticDefinition(fe.LinearElasticParameters(2, 0.25)),
            )


if __name__ == "__main__":
    unittest.main()
