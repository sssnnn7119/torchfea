#pragma once

#include "assembly/assembly.h"
#include "part/elements/dimension3/c3d4.h"
#include "controller.h"

namespace torchfea::test
{
    /// Defines an unplaced part to exercise its elements through the normal assembly lifecycle.
    ///
    /// @param[in] p_part Mesh and selections to register.
    /// @return Bound model without any device snapshots.
    inline std::shared_ptr<Assembly> mesh_assembly(PartDefinition p_part)
    {
        AssemblyDefinition definition;
        definition.add_part(PartDefinition(std::move(p_part)), "part");
        const torch::NoGradGuard numeric_phase;
        const auto assembly = definition.create_component();
        assembly->initialize();
        return assembly;
    }

    /// Defines a solid block for testing its geometry or constitutive law.
    ///
    /// @param[in] p_nodes Part-local coordinates.
    /// @param[in] p_block Element definition including its material.
    /// @return Mesh with a single named block.
    inline PartDefinition solid_mesh(const torch::Tensor &p_nodes, std::shared_ptr<const ElementDefinition> p_block)
    {
        PartDefinition mesh{PartParameters(p_nodes)};
        mesh.set_element(std::move(p_block), "block");
        return mesh;
    }

    /// Places a material on a unit tetrahedron for constitutive tests.
    ///
    /// @param[in] p_material Material under test.
    /// @return Mesh with a single tetrahedral block.
    inline PartDefinition material_mesh(std::shared_ptr<const MaterialDefinition> p_material)
    {
        const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
        return solid_mesh(nodes, std::make_shared<C3D4Definition>(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}},
                                                                  std::move(p_material)));
    }
} // namespace torchfea::test
