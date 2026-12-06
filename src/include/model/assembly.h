#pragma once
#include "model/instance.h"
#include <ATen/core/Tensor.h>
#include <set>
#include "model/loads/load.h"
#include "model/constraints/couple.h"
#include "model/reference_points.h"
#include "model/boundarys/base.h"

namespace torchfea
{
    class Potential;

    class Assembly
    {
        /// Resolves a node set used by a boundary or coupling on this instance.
        ///
        /// @param[in] p_instance Instance.
        /// @param[in] p_node_set Registered name of the nodal set.
        void require_node_set(const std::string &p_instance, const std::string &p_node_set) const;

      public:
        // Execution device for element integration and nodal assembly. ABI arrays remain host-owned.
        at::Device m_device{at::kCPU};
        Instance m_instance;
        std::set<std::string> m_disabled_instances;
        /// Queries whether the solid block contributes internal energy and activates nodal DOFs.
        ///
        /// @param[in] p_block Element connectivity and material assignments.
        /// @return Whether the block belongs to an enabled instance.
        bool block_enabled(const std::string &p_block) const;
        std::map<std::string, std::vector<MaterialRegion>> m_material_overrides;
        std::vector<Load> m_loads;
        std::vector<BoundaryDefinition> m_boundaries;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<Couple> m_constraints;

        /// Prepares the assembled potential for the active loads, materials and constraints.
        /// @return Evaluation state borrowing this assembly for the duration of the solve.
        Potential prepare_potential() const &;
        /// Prevents preparation from borrowing a temporary assembly.
        Potential prepare_potential() const && = delete;

        /// Assembles the reduced analytic cell forces with a differentiable coordinate map.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Reduced analytic cell forces with a differentiable coordinate map.
        at::Tensor assemble_force(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                  const at::Tensor &p_loads) const;
        /// Registers a load in assembly order.
        ///
        /// @param[in] p_load Load definition to register or evaluate.
        void add_load(Load p_load);
        /// Copies load tensors before lending or cloning a numerical model.
        void freeze_load_parameters();
        /// Counts the scalar parameters across registered loads.
        ///
        /// @return Number of scalar load parameters.
        size_t load_parameter_count() const;
        /// Flattens the registered load parameters in assembly order.
        ///
        /// @return Registered load parameters in assembly order.
        std::vector<double> load_parameters() const;
        /// Fixes the Cartesian coordinates of a node set.
        /// @param[in] p_boundary Instance and node set to fix.
        void add_boundary(BoundaryDefinition p_boundary);
        /// Adds a reference point in the undeformed configuration.
        /// @param[in] p_reference Reference point in model coordinates.
        /// @return Zero-based reference point index.
        int add_reference_point(ReferencePoint p_reference);
        /// Couples a node set to an existing reference point.
        /// @param[in] p_constraint Instance, node set and reference point index.
        void add_constraint(Couple p_constraint);
    };
} // namespace torchfea
