"""Check the public component responses against the assembled finite-element system."""

import unittest

import torch
from test_bindings import apply_design, model

import torchfea as fe


class Contributions(unittest.TestCase):
    def test_component_assembly(self):
        """Reconstruct force, tangent and energy from the separate model contributions."""
        controller = model()
        assembly = controller.initialize()
        instance = assembly.get_instance("ins")
        block = instance.get_part().get_element("solid")
        load = assembly.get_load("load")
        gc = torch.tensor([0.001], dtype=torch.float64, requires_grad=True)
        rgc = assembly.gc_to_rgc(gc)
        local = instance.get_local_displacement(rgc)
        with self.assertRaisesRegex(ValueError, "prepare"):
            block.get_force(local)
        assembly.prepare()
        assembly.apply(None, controller.solver.get_step("pressure"))

        def evaluate(component, displacement):
            """Scatter the unassembled contributions, including repeated indices."""
            response = component.get_force_and_tangent(displacement)
            self.assertIsInstance(response, fe.ForceAndTangent)
            force = component.get_force(displacement)
            torch.testing.assert_close(force, response.force)
            response.force.indices.zero_()
            torch.testing.assert_close(component.get_force(displacement), force)
            size = displacement.numel()
            return (
                component.get_potential_energy(displacement),
                torch.zeros_like(displacement).index_add(
                    0, force.indices, force.values
                ),
                torch.sparse_coo_tensor(
                    response.indices, response.values, (size, size)
                ).to_dense(),
            )

        internal = evaluate(instance, rgc)
        external = evaluate(load, rgc)
        energy, force, tangent = evaluate(block, local)
        n = local.numel()
        torch.testing.assert_close(energy, internal[0])
        torch.testing.assert_close(force, internal[1][:n])
        torch.testing.assert_close(tangent, internal[2][:n, :n])
        system = assembly.assemble_rgc_system(gc)
        torch.testing.assert_close(
            internal[0] - external[0], assembly.total_potential_energy(gc)
        )
        torch.testing.assert_close(
            internal[1] - external[1], assembly.assemble_rgc_force(gc)
        )
        torch.testing.assert_close(
            internal[2] - external[2], system.stiffness.to_dense()
        )

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_mixed_parameter_columns(self):
        """Check a three-column moment followed by a scalar pressure against finite differences."""

        def solve(height):
            controller = model(height)
            controller.definition.add_load(fe.MomentDefinition("rp"), "moment")
            controller.solver.get_step("pressure").set_load_parameters(
                "moment", fe.MomentParameters([0.0, 0.001, 0.0])
            )
            results = controller.solve()
            self.assertTrue(results[0].converged)
            analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
            return analyzer, controller.definition.get_part("P").parameters.nodes

        def objective(blocks):
            return blocks["moment"][0, 1] + 2 * blocks["load"][0, 0]

        analyzer, design = solve(1.0)
        gradient = analyzer.get_jacobian_sensitivity(
            "pressure",
            ["moment", "load"],
            design,
            apply_design,
            lambda states: objective(states["pressure"].jacobian),
        )
        h = 1e-4
        plus, minus = (
            objective(solve(height)[0].get_jacobian("pressure")["pressure"])
            for height in (1 + h, 1 - h)
        )
        torch.testing.assert_close(
            gradient[3, 2], (plus - minus) / (2 * h), rtol=1e-5, atol=1e-8
        )

        full = analyzer.get_jacobian("pressure")["pressure"]

        def selected(states):
            blocks = states["pressure"].jacobian
            torch.testing.assert_close(blocks["moment"], full["moment"][:, columns])
            torch.testing.assert_close(blocks["load"], full["load"])
            # The active Y moment is the first requested column in both selections.
            return blocks["moment"][0, 0] + 2 * blocks["load"][0, 0]

        for columns in ([1], [1, 0]):
            with self.subTest(columns=columns):
                actual = analyzer.get_jacobian_sensitivity(
                    "pressure",
                    {"pressure": {"moment": columns, "load": [0]}},
                    design,
                    apply_design,
                    selected,
                )
                torch.testing.assert_close(actual, gradient)

        with self.assertRaisesRegex((ValueError, RuntimeError), "(?i)column|index"):
            analyzer.get_jacobian_sensitivity(
                "pressure",
                {"pressure": {"moment": [3]}},
                design,
                apply_design,
                lambda states: self.fail("Invalid column reached the objective"),
            )

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_jacobian_blocks(self):
        """Two pressure loads on the same face have identical columns at each equilibrium."""
        controller = model()
        solver = controller.solver
        self.assertEqual(solver.get_linear_solver_backend(), "not_run")
        controller.definition.add_load(fe.PressureDefinition("ins", "face"), "extra")
        solver.get_step("pressure").set_load_parameters(
            "extra", fe.PressureParameters(0.002)
        )
        solver.add_step(
            fe.WorkCondition(
                "second",
                {
                    "load": fe.PressureParameters(0.015),
                    "extra": fe.PressureParameters(0.005),
                },
            ),
            "pressure",
        )
        first, second = controller.solve()
        self.assertTrue(first.converged and second.converged)
        self.assertEqual(solver.get_linear_solver_backend(), second.backend)
        original = first.gc
        first.gc.zero_()
        torch.testing.assert_close(first.gc, original)
        analyzer = fe.StaticSensitivityAnalyzer(controller.definition, [first, second])
        blocks = analyzer.get_jacobian(["second", "pressure"], ["extra", "load"])
        self.assertEqual(list(blocks), ["second", "pressure"])
        for step, columns in blocks.items():
            self.assertEqual(list(columns), ["extra", "load"])
            reference = analyzer.get_jacobian(step, "load")[step]["load"]
            self.assertGreater(reference.abs().sum().item(), 0)
            torch.testing.assert_close(columns["extra"], reference)
            torch.testing.assert_close(columns["load"], reference)

        def selected(states):
            self.assertEqual(states["second"].jacobian, {})
            self.assertEqual(set(states["pressure"].jacobian), {"load"})
            return states["pressure"].jacobian["load"].sum() + states["second"].gc.sum()

        gradient = analyzer.get_jacobian_sensitivity(
            ["second", "pressure"],
            {"pressure": {"load": [0]}},
            controller.definition.get_part("P").parameters.nodes,
            apply_design,
            selected,
        )
        self.assertTrue(gradient.isfinite().all())
        controller.initialize()
        self.assertEqual(solver.get_linear_solver_backend(), "not_run")

    @unittest.skipUnless(fe.sensitivity.is_available(), "Sensitivity module disabled")
    def test_multistep_jacobian_sensitivity(self):
        """Couple displacements and different Jacobian columns across two steps."""
        steps = ["second", "pressure"]
        columns = {"pressure": {"force": [2, 0]}, "second": {"load": [0]}}

        def solve(height):
            controller = model(height)
            controller.definition.boundaries["hinge"].components = (3, 4, 5)
            controller.definition.add_load(fe.ConcentrateForceDefinition("rp"), "force")
            controller.solver.get_step("pressure").set_load_parameters(
                "force", fe.ConcentrateForceParameters([0.005, 0, -0.03])
            )
            controller.solver.add_step(
                fe.WorkCondition(
                    "second",
                    {
                        "force": fe.ConcentrateForceParameters([-0.012, 0.003, 0.02]),
                        "load": fe.PressureParameters(0.04),
                    },
                )
            )
            results = controller.solve()
            self.assertTrue(all(r.converged for r in results))
            analyzer = fe.StaticSensitivityAnalyzer(controller.definition, results)
            return analyzer, controller.definition.get_part("P").parameters.nodes, results

        def objective(first, second, force, pressure):
            return (first + force[:, 0]).dot(second + force[:, 1] + pressure[:, 0])

        def evaluate(height):
            analyzer, _, (first, second) = solve(height)
            blocks = analyzer.get_jacobian(steps)
            return objective(
                first.gc,
                second.gc,
                blocks["pressure"]["force"][:, [2, 0]],
                blocks["second"]["load"],
            )

        def coupled(states):
            first, second = states["pressure"], states["second"]
            self.assertEqual(first.jacobian["force"].shape, (3, 2))
            return objective(
                first.gc, second.gc, first.jacobian["force"], second.jacobian["load"]
            )

        analyzer, design, _ = solve(1.0)
        gradient = analyzer.get_jacobian_sensitivity(
            steps, columns, design, apply_design, coupled
        )
        h = 1.0e-5
        finite = (evaluate(1 + h) - evaluate(1 - h)) / (2 * h)
        torch.testing.assert_close(gradient[3, 2], finite, rtol=1.0e-5, atol=1.0e-8)

        # A change of objective units must scale even very small Jacobian partials.
        scaled = analyzer.get_jacobian_sensitivity(
            steps, columns, design, apply_design, lambda states: 1e-12 * coupled(states)
        )
        torch.testing.assert_close(scaled * 1e12, gradient, rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
