"""Exercise ownership, caller graphs, adjoints and callbacks through the installed Python facade."""
from pathlib import Path
import ctypes
import sys
import tempfile
import unittest

import torch
import torchfea as fe


def make_model(p_x=.6, p_requires_grad=False):
    """Build a one-free-coordinate tetrahedron using only the public facade."""
    x = torch.tensor(p_x, dtype=torch.float64, requires_grad=p_requires_grad)
    d = 1 + x.square()
    assembly = fe.Assembly()
    part = fe.Part(torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]))
    element = fe.C3D4(torch.tensor([0], dtype=torch.int64), torch.tensor([[0, 1, 2, 3]], dtype=torch.int64))
    material = fe.LinearElastic(d, torch.tensor(.25))
    element.set_materials(material, "elastic")
    part.add_element(element, "tet")
    part.add_node_set("base", torch.tensor([0, 1, 2], dtype=torch.int64))
    part.add_node_set("tip", torch.tensor([3], dtype=torch.int64))
    part.add_surface_set("top", [(torch.tensor([0], dtype=torch.int64), 2)])
    assembly.add_part(part, "solid")
    zero = torch.zeros(3)
    assembly.add_instance(fe.Instance("solid", zero, zero), "instance")
    assembly.add_boundary(fe.BoundaryCondition("instance", "base"), "base")
    assembly.add_boundary(fe.BoundaryCondition("instance", "tip", [0, 1]), "guide")
    pressure = fe.Pressure("instance", "top", .02)
    assembly.add_load(pressure, "pressure")
    options = fe.StaticOptions()
    options.m_tol_error = 1e-11
    solver = fe.StaticImplicitSolver(options)
    controller = fe.FEAController()
    controller.assembly = assembly
    controller.solver = solver
    return controller, solver, material, pressure, x, d


def objective_value(p_x, p_jacobian=False, p_multistep=False):
    """Re-solve independent models for finite differences of displacement and load-Jacobian targets."""
    controller, solver, material, pressure, x, d = make_model(p_x)
    value = 0.
    for force in ([.02, .035] if p_multistep else [.02]):
        pressure.parameters = torch.tensor([force])
        result = controller.solve(need_jacobian=p_jacobian)
        assert result.converged
        value += result.gc.square().sum().item()
        if p_jacobian:
            value += .05 * result.get_jacobian("pressure").square().sum().item()
    return value if p_jacobian else value + d.item()


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fe.set_default_dtype(torch.float64)
        fe.set_num_threads(1)

    def assert_derivative(self, p_actual, p_function):
        """Compare an adjoint with independently solved central differences."""
        step = 1e-5
        expected = (p_function(.6 + step) - p_function(.6 - step)) / (2 * step)
        self.assertAlmostEqual(p_actual.item(), expected, delta=2e-6 * max(1., abs(expected)))

    def test_live_nonleaf_graph_and_equilibrium_vjp(self):
        self.assertIsInstance(fe.load_library(), ctypes.CDLL)
        self.assertNotIn('torchfea._torchfea', sys.modules)
        controller, solver, material, pressure, x, d = make_model(p_requires_grad=True)
        self.assertEqual(solver.linear_solver_backend, 'not_run')
        self.assertFalse(material.e.is_leaf)
        self.assertEqual(material.e.data_ptr(), d.data_ptr())
        self.assertAlmostEqual(torch.autograd.grad(material.e, x, retain_graph=True)[0].item(), 1.2)
        result = controller.solve()
        self.assertIn(solver.linear_solver_backend, ('pardiso', 'sparselu'))
        gc = result.prepare_autograd()
        gradient, = solver.get_vjp(result, gc.square().sum() + d, [x])
        self.assert_derivative(gradient, objective_value)
        self.assertFalse(gradient.requires_grad)

    def test_public_mesh_registries_placement_and_enabled_queries(self):
        nodes = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        connectivity = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        part = fe.Part(nodes)
        element = fe.C3D4(torch.tensor([41]), connectivity)
        part.add_element(element, 'z-block')
        part.add_element(element, 'a-block')
        self.assertEqual([part.get_element_name(index) for index in range(part.element_count)],
                         ['z-block', 'a-block'])
        part.delete_element('a-block')
        for name in ('z-set', '顶面'):
            part.add_node_set(name, torch.tensor([0, 1, 2]))
            part.add_element_set(name, torch.tensor([0]))
            part.add_surface_set(name, [(torch.tensor([41]), 0)])
        for category in ('node_set', 'element_set', 'surface_set'):
            count = getattr(part, 'get_' + category + '_count')()
            self.assertEqual([getattr(part, 'get_' + category + '_name')(index) for index in range(count)],
                             ['z-set', '顶面'])
            with self.assertRaises(fe.Error):
                getattr(part, 'get_' + category + '_name')(count)
        part.exterior_surface = '  z-set  '
        self.assertEqual(part.exterior_surface, 'z-set')
        self.assertIsInstance(part.get_element('z-block'), fe.Element3D)
        element.element_labels.fill_(-1)
        element.connectivity.fill_(-1)
        self.assertTrue(torch.equal(element.element_labels, torch.tensor([41])))
        self.assertTrue(torch.equal(element.connectivity, connectivity))

        translation = torch.tensor([1., 2., 3.])
        rotation = torch.tensor([0., 0., torch.pi / 2])
        instance = fe.Instance('solid', translation, rotation)
        self.assertEqual(instance.part_name, 'solid')
        with self.assertRaisesRegex(fe.Error, 'Initialize the assembly'):
            instance.get_part()
        for enabled in (False, None, True):
            instance.enabled = enabled
            self.assertIs(instance.enabled, enabled)
        instance.translation.fill_(999)
        instance.rotation.fill_(999)
        self.assertTrue(torch.equal(instance.translation, translation))
        self.assertTrue(torch.equal(instance.rotation, rotation))
        matrix = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.assertTrue(torch.allclose(instance.rotation_matrix, matrix, atol=1e-14))
        self.assertTrue(torch.equal(fe.Instance('solid').rotation_matrix, torch.eye(3)))
        assembly = fe.Assembly()
        assembly.add_part(part, 'solid')
        assembly.add_instance(instance, 'placed')
        assembly.initialize()
        retained = instance.part
        instance.close()
        part.close()
        assembly.close()
        self.assertTrue(torch.equal(retained.nodes, nodes))

        library = fe.load_library()
        output = ctypes.c_void_p(123)
        self.assertNotEqual(library.torchfea_function_BaseElement_get_connectivity(
            retained._borrow(), ctypes.byref(output)), 0)
        self.assertIsNone(output.value)
        count = ctypes.c_size_t(123)
        self.assertNotEqual(library.torchfea_function_Part_get_element_count(None, ctypes.byref(count)), 0)
        self.assertEqual(count.value, 0)
        required = ctypes.c_size_t(123)
        self.assertNotEqual(library.torchfea_function_Part_get_node_set_name(
            retained._borrow(), 99, None, 0, ctypes.byref(required)), 0)
        self.assertEqual(required.value, 0)
        flag = ctypes.c_int(123)
        self.assertNotEqual(library.torchfea_function_BaseObj_get_enabled(
            retained._borrow(), ctypes.byref(flag)), 0)
        self.assertEqual(flag.value, 0)

    def test_integration_point_results_and_upstream_gradients(self):
        nodes = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                             requires_grad=True)
        modulus = torch.tensor(12., requires_grad=True)
        material = fe.LinearElastic(modulus, torch.tensor(.25))
        part = fe.Part(nodes)
        element = fe.C3D4(torch.tensor([41]), torch.tensor([[0, 1, 2, 3]]))
        element.set_materials(material, 'elastic')
        part.add_element(element, 'tet')
        with self.assertRaisesRegex(fe.Error, 'Initialize the element'):
            element.get_gaussian_weights()
        part.initialize()
        element = part.get_element('tet')
        points = element.get_gaussian_points(nodes)
        weights = element.gaussian_weights
        self.assertEqual(tuple(points.shape), (1, 1, 3))
        self.assertTrue(torch.allclose(points, nodes.mean(0).reshape(1, 1, 3)))
        self.assertTrue(torch.allclose(weights, torch.tensor([[1. / 6]])))
        point_grad, = torch.autograd.grad(points.sum(), nodes, retain_graph=True)
        self.assertTrue(torch.allclose(point_grad, torch.full_like(nodes, .25)))
        volume_grad, = torch.autograd.grad(weights.sum(), nodes, retain_graph=True)
        shape_grad = torch.tensor([[-1., -1., -1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        self.assertTrue(torch.allclose(volume_grad, shape_grad / 6))

        reference_f = torch.tensor([[1.1, .2, 0.], [-.1, .95, 0.], [0., 0., 1.05]])
        displacement = (nodes.detach() @ (reference_f - torch.eye(3)).T).requires_grad_()
        reference_f = reference_f.reshape(1, 1, 3, 3).requires_grad_()
        reference_energy = material.strain_energy_density_c3(reference_f)
        reference_piola, = torch.autograd.grad(reference_energy.sum(), reference_f, create_graph=True)
        gradient = element.get_deformation_gradient(displacement)
        energy = element.get_strain_energy_density(displacement)
        piola = element.get_first_piola_stress(displacement)
        cauchy = element.get_cauchy_stress(displacement)
        expected_cauchy = reference_piola @ reference_f.transpose(-1, -2) / reference_f.det()[..., None, None]
        self.assertTrue(torch.allclose(gradient, reference_f, atol=1e-12))
        self.assertTrue(torch.allclose(energy, reference_energy, atol=1e-12))
        self.assertTrue(torch.allclose(piola, reference_piola, atol=1e-12))
        self.assertTrue(torch.allclose(cauchy, expected_cauchy, atol=1e-12))
        self.assertTrue(torch.allclose(cauchy, cauchy.transpose(-1, -2), atol=1e-12))
        actual_grad, = torch.autograd.grad(piola.sum(), modulus, retain_graph=True)
        expected_grad, = torch.autograd.grad(reference_piola.sum(), modulus, retain_graph=True)
        self.assertTrue(torch.allclose(actual_grad, expected_grad, atol=1e-12))
        displacement_grad, = torch.autograd.grad(energy.sum(), displacement, retain_graph=True)
        self.assertTrue(torch.allclose(displacement_grad, shape_grad @ reference_piola[0, 0].T, atol=1e-12))
        with self.assertRaisesRegex(fe.Error, 'positive deformation'):
            element.get_cauchy_stress(nodes.detach() @ torch.diag(torch.tensor([-2., 0., 0.])))

    def test_derived_registry_objects_and_invalid_types(self):
        controller, solver, material, pressure, x, d = make_model()
        retrieved = controller.assembly.get_part('solid').get_element('tet').get_material('elastic')
        self.assertIsInstance(retrieved, fe.LinearElastic)
        self.assertEqual(retrieved.e.data_ptr(), d.data_ptr())
        self.assertIsInstance(controller.solver, fe.StaticImplicitSolver)
        self.assertIsInstance(retrieved.as_type(fe.MaterialsBase), fe.MaterialsBase)
        with self.assertRaises(fe.Error):
            pressure.as_type(fe.LinearElastic)
        with self.assertRaises(TypeError):
            controller.set_solver(fe.Part(torch.zeros((1, 3))))
        assembly = controller.assembly
        assembly.add_reference_point(fe.ReferencePoint(torch.zeros(3)), 'rp')
        assembly.add_constraint(fe.Couple('instance', 'tip', 'rp'), 'couple')
        assembly.add_boundary(fe.BoundaryConditionRp('rp'), 'rp-guide')
        self.assertIsInstance(assembly.get_constraint('couple'), fe.Couple)
        self.assertIsInstance(assembly.get_boundary('rp-guide'), fe.BoundaryConditionRp)

    def test_inp_export_of_capi_created_element(self):
        controller, *_ = make_model()
        controller.initialize()
        deck = fe.FeaInp.from_controller(controller)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.inp'
            deck.to_inp(path)
            self.assertIn('C3D4', path.read_text())
            copy = Path(directory) / 'copy.inp'
            fe.FeaInp.from_inp(path).to_inp(copy)
            self.assertEqual(path.read_bytes(), copy.read_bytes())

    def test_sensitivity_callbacks_and_retained_borrowed_objects(self):
        controller, solver, material, pressure, x, d = make_model()
        result = controller.solve()
        state = {}
        retained = []
        def apply(p_assembly, p_leaf):
            retained.append(p_assembly)
            state["leaf"] = p_leaf
            material.e = 1 + p_leaf.square()
        def objective(p_result, p_assembly):
            return p_result.gc.square().sum() + 1 + state["leaf"].square()
        gradient = solver.get_sensitivity(result, x, apply, objective)
        self.assert_derivative(gradient, objective_value)
        self.assertEqual(tuple(retained[0].get_part("solid").nodes.shape), (4, 3))

    def test_geometry_sensitivity_matches_finite_difference(self):
        controller, solver, *_ = make_model()
        result = controller.solve()
        design = controller.assembly.get_part('solid').nodes
        direction = torch.cos(torch.arange(design.numel(), dtype=design.dtype)).reshape_as(design)

        def apply(p_assembly, p_nodes):
            p_assembly.get_part('solid').nodes = p_nodes

        gradient = solver.get_sensitivity(result, design, apply,
                                          lambda p_result, p_assembly: p_result.gc.square().sum())

        def objective(p_offset):
            model, *_ = make_model()
            model.assembly.get_part('solid').nodes = design + p_offset * direction
            state = model.solve()
            self.assertTrue(state.converged)
            return state.gc.square().sum().item()

        step = 1e-5
        expected = (objective(step) - objective(-step)) / (2 * step)
        self.assertAlmostEqual((gradient * direction).sum().item(), expected,
                               delta=2e-6 * max(1., abs(expected)))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_geometry_sensitivity_after_device_change(self):
        def evaluate(p_device, p_jacobian):
            controller, solver, *_ = make_model()
            controller.initialize()
            controller.change_device(p_device)
            result = controller.solve(initialize=False, need_jacobian=p_jacobian)
            self.assertTrue(result.converged)
            design = controller.assembly.get_part('solid').nodes

            def apply(p_assembly, p_nodes):
                p_assembly.get_part('solid').nodes = p_nodes

            def objective(p_result, p_assembly):
                value = p_result.gc.square().sum()
                if p_jacobian:
                    value = value + .05 * p_result.get_jacobian('pressure').square().sum()
                return value

            if p_jacobian:
                gradient = solver.get_jacobian_sensitivity(result, design, ['pressure'], apply, objective)
            else:
                gradient = solver.get_sensitivity(result, design, apply, objective)
            self.assertEqual(gradient.device.type, torch.device(p_device).type)
            self.assertEqual(gradient.dtype, design.dtype)
            self.assertTrue(torch.isfinite(gradient).all())
            return result.gc.cpu(), gradient.cpu()

        for jacobian in (False, True):
            with self.subTest(jacobian=jacobian):
                expected = evaluate('cpu', jacobian)
                actual = evaluate('cuda', jacobian)
                for value, reference in zip(actual, expected):
                    self.assertTrue(torch.allclose(value, reference, rtol=1e-6, atol=1e-9))

    def test_callback_exception_preserves_original_python_exception(self):
        controller, solver, material, pressure, x, d = make_model()
        result = controller.solve()
        class CallbackFailure(ValueError):
            pass
        def apply(p_assembly, p_leaf):
            raise CallbackFailure("original apply failure")
        with self.assertRaisesRegex(CallbackFailure, "original apply failure"):
            solver.get_sensitivity(result, x, apply, lambda p_result, p_assembly: p_result.gc.sum())
        def apply_valid(p_assembly, p_leaf):
            material.e = 1 + p_leaf.square()
        def objective_failure(p_result, p_assembly):
            raise CallbackFailure('original objective failure')
        with self.assertRaisesRegex(CallbackFailure, 'original objective failure'):
            solver.get_sensitivity(controller.solve(), x, apply_valid, objective_failure)

    def test_model_factories_and_option_layouts(self):
        scalar = lambda p_value: torch.tensor(p_value, dtype=torch.float64)
        materials = [
            fe.NeoHookean(scalar(2), scalar(10)), fe.NeoHookeanLnJ(scalar(2), scalar(10)),
            fe.MooneyRivlin(scalar(.2), scalar(.1), scalar(10)),
            fe.Yeoh(scalar(.2), scalar(.1), scalar(.01), scalar(10)),
            fe.Gent(scalar(2), scalar(10), scalar(10)), fe.ArrudaBoyce(scalar(2), scalar(10), scalar(10)),
            fe.Ogden(torch.tensor([2., 1.]), torch.tensor([1., 2.]), scalar(10)),
        ]
        for material in materials:
            self.assertIsInstance(material, fe.MaterialsBase)
            self.assertTrue(torch.isfinite(material.strain_energy_density_c3(torch.eye(3))).all())
        for width in (4, 6, 8, 10, 15, 20):
            element = getattr(fe, f'C3D{width}')(torch.tensor([0]), torch.arange(width).reshape(1, width))
            self.assertIsInstance(element, fe.BaseElement)
        for name, width in (('T3', 3), ('T6', 6), ('Q4', 4), ('Q8', 8)):
            surface = getattr(fe, name)(torch.arange(width).reshape(1, width))
            self.assertIsInstance(surface, fe.BaseSurface)
        point = torch.tensor([0., 0., 0.])
        loads = [
            fe.ConcentrateForce('rp', [0., 1., 2.]), fe.Moment('rp', [0., 1., 2.]),
            fe.BodyForce('instance', 'tet', [0., -1., 0.]), fe.PenaltyDof('rp', 0, 0., 2.),
            fe.SpringRpRp('a', 'b', 2.), fe.SpringRpPoint('a', [0., 0., 0.], 2., 1.),
            fe.SphericalJoint('a', 'b', point, 2.),
            fe.SingleDoFJoint('a', 'b', point, torch.tensor([1., 0., 0., 0., 0., 0.]), 2.),
            fe.Contact('a', 'surface', 'b', 'surface'), fe.ContactSelf('a', 'surface'),
        ]
        for load in loads:
            self.assertIsInstance(load, fe.BaseLoad)
        options = fe.ContactOptions.self_contact()
        options.m_pair_batch_size = 17
        self.assertIsInstance(fe.ContactSelf('a', 'surface', options), fe.ContactSelf)

    def test_single_state_jacobian_sensitivity(self):
        controller, solver, material, pressure, x, d = make_model()
        result = controller.solve(need_jacobian=True)
        def apply(p_assembly, p_leaf):
            material.e = 1 + p_leaf.square()
        def objective(p_result, p_assembly):
            return p_result.gc.square().sum() + .05 * p_result.get_jacobian("pressure").square().sum()
        gradient = solver.get_jacobian_sensitivity(result, x, ["pressure"], apply, objective)
        self.assert_derivative(gradient, lambda p_x: objective_value(p_x, True))

    def test_multistep_jacobian_sensitivity(self):
        controller, solver, material, pressure, x, d = make_model()
        states = []
        for force in (.02, .035):
            pressure.parameters = torch.tensor([force])
            states.append(controller.solve(need_jacobian=True))
        def apply(p_assembly, p_leaf):
            material.e = 1 + p_leaf.square()
        def objective(p_results, p_assembly):
            return sum(p_result.gc.square().sum() + .05 * p_result.get_jacobian("pressure").square().sum()
                       for p_result in p_results)
        gradient = solver.get_jacobian_sensitivity_multistep(states, x, ["pressure"], apply, objective)
        self.assert_derivative(gradient, lambda p_x: objective_value(p_x, True, True))

    def test_lifetimes_errors_and_work_condition_roundtrip(self):
        controller, solver, material, pressure, x, d = make_model()
        result = controller.solve()
        model_hash = controller.model_hash
        with tempfile.TemporaryDirectory() as directory:
            result_path = str(Path(directory) / "result.npz")
            model_path = str(Path(directory) / "model.npz")
            result.save(result_path)
            controller.save_model(model_path)
            pressure.parameters = torch.tensor([.09])
            self.assertEqual(controller.model_hash, model_hash)
            restored = fe.StaticResult.load(result_path)
            controller.assembly.set_work_conditions(restored.work_conditions)
            controller.initialize()
            self.assertLess(controller.assembly.assemble_force(restored.gc).abs().max().item(), 1e-8)
            self.assertEqual(fe.load_model(model_path).model_hash, model_hash)
        part = controller.assembly.get_part("solid")
        controller.close()
        self.assertEqual(tuple(part.nodes.shape), (4, 3))
        self.assertFalse(controller.is_open)
        with self.assertRaisesRegex(fe.Error, "closed"):
            controller.get_assembly()
        with self.assertRaises(fe.Error):
            part.get_element("missing")


if __name__ == "__main__":
    unittest.main()
