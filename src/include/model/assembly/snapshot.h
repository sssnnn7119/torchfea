#pragma once
#include "model/energy_block.h"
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

    /// Stores placed mesh geometry and conditions for one numerical analysis.
    class AssemblySnapshot
    {
        /// Resolves a node set used by a boundary or coupling on this instance.
        ///
        /// @param[in] p_instance Registered name of the placed instance.
        /// @param[in] p_node_set Registered name of the nodal set.
        void require_node_set(const std::string &p_instance, const std::string &p_node_set) const;
        /// Initializes integration blocks on an optional differentiable reference mesh.
        /// @param[in] p_reference Reference nodes, or an undefined tensor for the configured mesh.
        /// @param[in] p_with_tangent Whether to prepare the sparse nodal tangent.
        /// @return Owned analysis state.
        Potential initialize_analysis(const at::Tensor &p_reference, bool p_with_tangent) const;

      public:
        // Execution device for element integration and nodal assembly. ABI arrays remain host-owned.
        at::Device m_device{at::kCPU};
        Instance m_instance;
        std::set<std::string> m_disabled_instances;
        /// Queries whether the solid block contributes internal energy and activates nodal DOFs.
        ///
        /// @param[in] p_block Placed element-block name.
        /// @return Whether the block belongs to an enabled instance.
        bool block_enabled(const std::string &p_block) const;
        std::map<std::string, std::vector<MaterialRegion>> m_material_overrides;
        std::vector<Load> m_loads;
        std::vector<BoundaryDefinition> m_boundaries;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<Couple> m_constraints;

        /// Builds the active element and load blocks for the supplied reference mesh.
        /// @param[in] p_reference Undeformed coordinates in mesh node order.
        /// @return Owned blocks and their weights in numerical assembly order.
        std::vector<EnergyTerm> energy_terms(const Tensor &p_reference) const;

        /// Allocates RGC, initializes the integration objects and builds the retained DOF map.
        /// @return Independently owned evaluation state for the current analysis.
        Potential initialize() const;
        /// Initializes the objects and RGC map for a solver that only evaluates forces.
        /// @return Force evaluation state with the configured geometry and load values.
        Potential initialize_force() const;

        /// Assembles the reduced analytic cell forces with a differentiable coordinate map.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Differentiable reference coordinates of shape [node_count, 3].
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Reduced analytic cell forces with a differentiable coordinate map.
        at::Tensor assemble_force(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                  const at::Tensor &p_loads) const;
        /// Registers a load in assembly order.
        ///
        /// @param[in] p_load Load definition moved into the snapshot.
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
