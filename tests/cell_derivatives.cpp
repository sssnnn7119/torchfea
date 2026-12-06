#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/base.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/isotropic.h"
#include "model/loads/pressure.h"
#include <concepts>
#include <iostream>
#include <stdexcept>

namespace
{
    using namespace torchfea;

    static_assert(std::derived_from<C3D4, Element3D> && std::derived_from<Element3D, BaseElement>);
    static_assert(std::derived_from<NeoHookeanLnJ, NeoHookean>);
    static_assert(std::derived_from<MooneyRivlin, InvariantHyperelastic>);

    /// Checks all force components and tangent columns independently for every cell in a batch.
    ///
    /// @param[in] p_block Element connectivity and material assignments.
    /// @param[in] p_positions Current Cartesian coordinates in mesh order.
    void check_derivatives(const EnergyBlock &p_block, const Tensor &p_positions)
    {
        const auto value = p_block.evaluate(p_positions, 0, true);
        const auto flat = p_positions.flatten(1);
        const double step = 1e-6;
        for (int axis = 0; axis < flat.size(1); ++axis)
        {
            auto delta = at::zeros_like(flat);
            delta.select(1, axis).fill_(step);
            const auto plus = p_block.evaluate(p_positions + delta.view_as(p_positions), 0, true);
            const auto minus = p_block.evaluate(p_positions - delta.view_as(p_positions), 0, true);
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
        const auto tail = p_block.evaluate(p_positions.narrow(0, last, 1), last, true);
        if (!at::allclose(tail.m_tangent[0], value.m_tangent[last]) ||
            !at::allclose(tail.m_residual[0], value.m_residual[last]) ||
            !at::allclose(p_block.evaluate(p_positions, 0, false).m_energy, value.m_energy))
        {
            throw std::runtime_error("Inconsistent batch or energy-only evaluation");
        }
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
        check_derivatives(tetrahedra, deformed.index({tetrahedra.cells()}));
        ElementBlock linear = solids;
        linear.m_material = ElementBlock::Material::linear_elastic;
        C3D4 elastic;
        elastic.initialize(linear, reference);
        check_derivatives(elastic, deformed.index({elastic.cells()}));
        const MaterialRegion region{"invariant", "MooneyRivlin", {},
                                    {at::tensor({0.2, 0.3}, at::kDouble), at::tensor(0.1, at::kDouble),
                                     at::tensor(4.0, at::kDouble)}, true};
        const auto assigned = make_element(solids, reference, region);
        check_derivatives(*assigned, deformed.index({assigned->cells()}));
        // Include a face in a plane through the origin and both orientations of an off-plane face.
        const PressureBlock faces({{0, 1, 2}, {1, 2, 3}, {1, 3, 2}});
        const auto positions = deformed.index({faces.cells()});
        check_derivatives(faces, positions);
        const auto volumes = faces.evaluate(positions, 0, false).m_energy;
        if (volumes[0].item<double>() != 0 || volumes[1].item<double>() <= 0 ||
            !at::allclose(volumes[1], -volumes[2]))
        {
            throw std::runtime_error("Incorrect pressure face orientation");
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
