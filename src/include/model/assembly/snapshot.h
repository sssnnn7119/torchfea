#pragma once
#include "model/boundarys/base.h"
#include "model/constraints/couple.h"
#include "model/instance.h"
#include "model/loads/body_force.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/pressure.h"
#include "model/loads/reference_point_load.h"
#include "model/loads/spring.h"
#include "model/reference_points.h"
#include <ATen/core/Tensor.h>
#include <set>
#include <variant>

namespace torchfea
{
    class BaseElement;
    class AssemblyAnalysis;

    /// Owns a named concrete load that can be copied into a solver analysis.
    struct RegisteredLoad
    {
        using Model = std::variant<Pressure, BodyForce, ConcentrateForce, Moment, PenaltyDoF, Spring>;

        std::string m_name; ///< Name used by load ordering and work conditions.
        Model m_model;     ///< Concrete load in the placed assembly.

        /// Returns the load through its common interface.
        /// @return Borrowed concrete load.
        BaseLoad &object()
        {
            return std::visit([](auto &p_load) -> BaseLoad & { return p_load; }, m_model);
        }
        /// Returns the load through its read-only interface.
        /// @return Borrowed concrete load.
        const BaseLoad &object() const
        {
            return std::visit([](const auto &p_load) -> const BaseLoad & { return p_load; }, m_model);
        }
    };

    /// Stores placed mesh geometry and conditions for one numerical analysis.
    class AssemblySnapshot
    {
        friend class AssemblyAnalysis;

        /// Resolves a node set used by a boundary or coupling on this instance.
        ///
        /// @param[in] p_instance Registered name of the placed instance.
        /// @param[in] p_node_set Registered name of the nodal set.
        void require_node_set(const std::string &p_instance, const std::string &p_node_set) const;
        /// Initializes the active solid elements with their assigned materials.
        /// @param[in] p_reference Undeformed coordinates in mesh node order.
        /// @return Initialized solid elements with their own connectivity and integration data.
        std::vector<std::unique_ptr<BaseElement>> initialize_elements(const at::Tensor &p_reference) const;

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
        std::vector<RegisteredLoad> m_loads;
        std::vector<BoundaryDefinition> m_boundaries;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<Couple> m_constraints;

        /// Allocates RGC, initializes the integration objects and builds the retained DOF map.
        /// @return Independently owned evaluation state for the current analysis.
        AssemblyAnalysis initialize() const;
        /// Initializes the objects and RGC map for a solver that only evaluates forces.
        /// @return Force evaluation state with the configured geometry and load values.
        AssemblyAnalysis initialize_force() const;

        /// Assembles the reduced analytic cell forces with a differentiable coordinate map.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Differentiable reference coordinates of shape [node_count, 3].
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Reduced analytic cell forces with a differentiable coordinate map.
        at::Tensor assemble_force(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                  const at::Tensor &p_loads) const;
        /// Assembles the differentiable total potential of the elements and loads.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Differentiable reference coordinates of shape [node_count, 3].
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Scalar total potential energy.
        at::Tensor potential_energy(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                    const at::Tensor &p_loads) const;
        /// Registers a load in assembly order.
        ///
        /// @param[in] p_name Registered name of the load.
        /// @param[in] p_load Concrete load moved into the assembly.
        void add_load(std::string p_name, RegisteredLoad::Model p_load);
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
