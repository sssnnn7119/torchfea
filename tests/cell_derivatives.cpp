#include "bindings/coordinate_fields.h"
#include "bindings/definition_initialization.h"
#include "controller.h"
#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/base.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/loads/pressure.h"
#include "solver/sparse_solver.h"
#include "utils/rotation.h"
#include <concepts>
#include <functional>
#include <iostream>
#include <stdexcept>

namespace
{
    using namespace torchfea;

    static_assert(std::derived_from<C3D4, Element_3D> && std::derived_from<Element_3D, BaseElement>);
    static_assert(std::derived_from<NeoHookeanLnJ, NeoHookean>);
    static_assert(std::derived_from<MooneyRivlin, _InvariantHyperelastic>);

    /// Checks assembly initialization, load scaling and repeated solves on an editable tetrahedron.
    void check_controller_initializes_assembly()
    {
        FEAController controller;
        auto &assembly = controller.m_assembly;
        const auto part = c10::make_intrusive<DefinitionFields>("Part");
        initialize_part(*part, points(std::vector<Point>{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}));
        part->set_index_set(&MeshSetsMembers::m_set_nodes, "base", at::tensor({0, 1, 2}, at::kLong));
        const auto tetrahedron = c10::make_intrusive<DefinitionFields>("C3D4");
        initialize_base_element(*tetrahedron, at::tensor({0}, at::kLong),
                                at::tensor({0, 1, 2, 3}, at::kLong).reshape({1, 4}));
        const auto material = c10::make_intrusive<DefinitionFields>("LinearElastic");
        initialize_linear_elastic(*material, 1000., 0.3);
        tetrahedron->get_field(&ElementMembers::m_materials).value()->add("elastic", "", material);
        part->get_field(&PartMembers::m_elems).value()->add("solid", "", tetrahedron);
        assembly.get_parts()->add("tet", "", part);

        const auto instance = c10::make_intrusive<DefinitionFields>("Instance");
        initialize_base_members(*instance);
        initialize_instance(*instance, "tet", {}, {});
        assembly.get_instances()->add("tet", "", instance);
        const auto boundary = c10::make_intrusive<DefinitionFields>("Boundary_Condition");
        initialize_base_members(*boundary);
        initialize_boundary_condition(*boundary, "tet", "base", {});
        assembly.get_boundaries()->add("fixed", "", boundary);
        const auto load = c10::make_intrusive<DefinitionFields>("BodyForce");
        initialize_base_members(*load);
        load->write(&BodyForceMembers::m_instance_name, "tet");
        load->write(&BodyForceMembers::m_element_name, "solid");
        load->set_load_parameters(at::tensor({0., 0., 1.}, at::kDouble));
        assembly.get_loads()->add("body", "", load);

        assembly.initialize();
        const auto zero = at::zeros({assembly.size()}, at::kDouble);
        const auto full_residual = assembly.assemble_force(zero);
        assembly.set_load_factor(0.5);
        if (!at::allclose(assembly.assemble_force(zero), 0.5 * full_residual) ||
            assembly.load_parameters().back() != 1.)
            throw std::runtime_error("Load continuation changed the assembly's prescribed load");
        const auto first = controller.solve();
        load->set_load_parameters(at::tensor({0., 0., 2.}, at::kDouble));
        const auto second = controller.solve(std::nullopt, {}, false);
        if (!first.m_converged || !second.m_converged || assembly.offsets().back() != 12 ||
            first.m_GC.numel() != 3 || second.m_GC.numel() != 3 || first.m_GC[2].item<double>() <= 0 || second.m_GC[2].item<double>() <= first.m_GC[2].item<double>())
            throw std::runtime_error("Controller solve did not initialize the editable assembly and current loads");
    }

    /// Checks that direct and adjoint solves retain both triangles of a general tangent.
    void check_nonsymmetric_tangent()
    {
        const auto indices = at::tensor({0, 0, 1, 1, 0, 1, 0, 1}, at::kLong).view({2, 4});
        const auto values = at::tensor({3., 5., -1., 4.}, at::kDouble);
        const auto tangent = at::sparse_coo_tensor(indices, values, {2, 2}, values.options().layout(at::kSparse));
        const auto expected = at::tensor({1.2, -0.7}, at::kDouble);
        SparseSolver solver;
        solver.factorize(tangent);
        if (!at::allclose(solver.solve(tangent.mm(expected.unsqueeze(1)).squeeze(1)), expected) ||
            !at::allclose(solver.solve_transposed(tangent.t().mm(expected.unsqueeze(1)).squeeze(1)), expected))
            throw std::runtime_error("General tangent factors changed the direct or transposed system");
    }

    /// Checks all force components and tangent columns independently for every cell in a batch.
    ///
    /// @param[in] p_evaluate Evaluator of a local cell batch and its requested derivatives.
    /// @param[in] p_positions Current Cartesian coordinates in cell and local node order.
    template <class Evaluate> void check_derivatives(const Evaluate &p_evaluate, const Tensor &p_positions)
    {
        const auto value = p_evaluate(p_positions, 0, true, true);
        const auto flat = p_positions.flatten(1);
        const double step = 1e-6;
        for (int axis = 0; axis < flat.size(1); ++axis)
        {
            auto delta = at::zeros_like(flat);
            delta.select(1, axis).fill_(step);
            const auto plus = p_evaluate(p_positions + delta.view_as(p_positions), 0, true, true);
            const auto minus = p_evaluate(p_positions - delta.view_as(p_positions), 0, true, true);
            const auto force = (plus.m_energy - minus.m_energy) / (2 * step);
            const auto column = (plus.m_residual - minus.m_residual) / (2 * step);
            if (!at::allclose(value.m_residual.select(1, axis), force, 1e-7, 1e-9) ||
                !at::allclose(value.m_tangent.select(2, axis), column, 1e-7, 1e-9))
            {
                throw std::runtime_error("Local force or tangent failed central differences");
            }
        }
        // Later batches must use the matching reference geometry and material parameters.
        const auto last = p_positions.size(0) - 1;
        const auto tail = p_evaluate(p_positions.narrow(0, last, 1), last, true, true);
        if (!at::allclose(tail.m_tangent[0], value.m_tangent[last]) ||
            !at::allclose(tail.m_residual[0], value.m_residual[last]) ||
            !at::allclose(p_evaluate(p_positions, 0, false, false).m_energy, value.m_energy))
        {
            throw std::runtime_error("Inconsistent batch or energy-only evaluation");
        }
    }

    /// Checks every assembled solid force and tangent column against central differences.
    /// @param[in] p_element Initialized whole element block.
    /// @param[in] p_U Nodal displacements shared by all elements.
    void check_solid_derivatives(const BaseElement &p_element, const Tensor &p_U)
    {
        const auto response = p_element.structural_Force(p_U);
        const auto R = p_U.new_zeros({p_U.numel()}).scatter_add(0, response[0], response[1]);
        const auto K = at::sparse_coo_tensor(response[2], response[3], {p_U.numel(), p_U.numel()},
                                            response[3].options().layout(at::kSparse)).to_dense();
        constexpr double step = 1e-6;
        for (int64_t i = 0; i < p_U.numel(); ++i)
        {
            auto delta = at::zeros_like(p_U).flatten();
            delta[i] = step;
            const auto plus = p_element.structural_Force(p_U + delta.view_as(p_U), {}, true);
            const auto minus = p_element.structural_Force(p_U - delta.view_as(p_U), {}, true);
            const auto dR = (p_U.new_zeros({p_U.numel()}).scatter_add(0, plus[0], plus[1]) -
                             p_U.new_zeros({p_U.numel()}).scatter_add(0, minus[0], minus[1])) / (2 * step);
            const auto dE = (p_element.potential_Energy(p_U + delta.view_as(p_U)) -
                             p_element.potential_Energy(p_U - delta.view_as(p_U))) / (2 * step);
            if (!at::allclose(R[i], dE, 1e-7, 1e-9) || !at::allclose(K.select(1, i), dR, 1e-7, 1e-9))
                throw std::runtime_error("Whole-block solid response failed central differences");
        }
    }

    /// Checks the assembled response for shared nodes and a rotated displacement frame.
    /// @param[in] p_element Initialized block with connected cells.
    /// @param[in] p_RGC Nodal displacements in the rotated frame.
    void check_assembled_derivatives(const BaseElement &p_element, const Tensor &p_RGC)
    {
        const auto axes = rotation(at::tensor({0.4, 0.2, -0.1}, p_RGC.options()));
        const auto direction = at::sin(at::arange(p_RGC.numel(), p_RGC.options()));
        const auto load = p_element.structural_Force(p_RGC, axes);
        const auto R = p_RGC.new_zeros({p_RGC.numel()}).index_add(0, load[0], load[1]);
        const auto K = p_RGC.new_zeros({p_RGC.numel(), p_RGC.numel()})
                           .index_put_({load[2][0], load[2][1]}, load[3], true);
        constexpr double step = 1e-6;
        const auto positive = p_RGC + step * direction.view_as(p_RGC);
        const auto negative = p_RGC - step * direction.view_as(p_RGC);
        const auto plus = p_element.structural_Force(positive, axes, true);
        const auto minus = p_element.structural_Force(negative, axes, true);
        const auto gradient = (p_RGC.new_zeros({p_RGC.numel()})
                                   .index_add(0, plus[0], plus[1])
                                   .index_add(0, minus[0], -minus[1])) / (2 * step);
        const auto energy_gradient = (p_element.potential_Energy(positive, axes) -
                                      p_element.potential_Energy(negative, axes)) / (2 * step);
        if (!at::allclose(R.dot(direction), energy_gradient, 1e-7, 1e-9) ||
            !at::allclose(K.matmul(direction), gradient, 1e-7, 1e-9))
            throw std::runtime_error("Assembled response in a rotated frame failed central differences");
    }
} // namespace

/// Runs the native regression checks.
///
/// @return Zero on success, or a nonzero exit code on failure.
int main()
{
    using namespace torchfea;
    try
    {
        const std::vector<Point> nodes{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.2, 0.1, 1.7}};
        const auto reference = points(nodes);
        const ElementBlock solids{"C3D4", {0, 1, 2, 3, 0, 1, 2, 4}, {0.45, 0.9}, {4.5, 3.1}};
        C3D4 tetrahedra;
        tetrahedra.initialize(solids, reference);
        const std::vector<Point> moved{
            {0.1, 0.2, 0.0}, {1.3, -0.1, 0.0}, {0.2, 0.85, 0.0}, {0.4, 0.1, 0.92}, {0.1, 0.2, 1.8}};
        const auto deformed = points(moved);
        check_solid_derivatives(tetrahedra, deformed - reference);
        check_assembled_derivatives(tetrahedra, deformed - reference);
        ElementBlock linear = solids;
        linear.m_material = ElementBlock::Material::linear_elastic;
        C3D4 elastic;
        elastic.initialize(linear, reference);
        check_solid_derivatives(elastic, deformed - reference);
        const MaterialRegion region{"invariant", "MooneyRivlin", {},
                                    {at::tensor({0.2, 0.3}, at::kDouble), at::tensor(0.1, at::kDouble),
                                     at::tensor(4.0, at::kDouble)}, true};
        const auto assigned = make_element(solids, reference, region);
        check_solid_derivatives(*assigned, deformed - reference);
        // Include a face in a plane through the origin and both orientations of an off-plane face.
        const auto faces = connectivity(std::vector<Face>{{0, 1, 2}, {1, 2, 3}, {1, 3, 2}});
        const auto positions = deformed.index({faces});
        const auto evaluate_pressure = [](const Tensor &p_positions, int64_t, bool p_derivatives,
                                         bool p_tangent) {
            return Pressure::evaluate_faces(p_positions, p_derivatives, p_tangent);
        };
        check_derivatives(evaluate_pressure, positions);
        const auto volumes = Pressure::evaluate_faces(positions, false).m_energy;
        if (volumes[0].item<double>() != 0 || volumes[1].item<double>() <= 0 ||
            !at::allclose(volumes[1], -volumes[2]))
        {
            throw std::runtime_error("Incorrect pressure face orientation");
        }
        const auto quadrilaterals = connectivity(std::vector<std::array<int32_t, 4>>{{0, 1, 3, 2}, {0, 1, 4, 2}});
        check_derivatives(evaluate_pressure, deformed.index({quadrilaterals}));
        check_nonsymmetric_tangent();
        check_controller_initializes_assembly();
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
