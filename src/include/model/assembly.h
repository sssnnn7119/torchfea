#pragma once
#include "model/instance.h"
#include <ATen/core/Tensor.h>
#include "model/loads/pressure.h"
#include "model/constraints/couple.h"
#include "model/reference_points.h"
#include "model/boundarys/boundary_condition.h"

namespace torchfea
{
    class Assembly
    {
        /// Resolves a node set used by a boundary or coupling on this instance.
        void require_node_set(const std::string &p_instance, const std::string &p_node_set) const;

      public:
        Instance m_instance;
        std::vector<Pressure> m_loads;
        std::vector<BoundaryCondition> m_boundaries;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<Couple> m_constraints;

        /// Assembles the reduced analytic cell forces with a differentiable coordinate map.
        at::Tensor assemble_force(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                  const at::Tensor &p_loads) const;
        /// Registers a named pressure on an instance surface.
        /// @param[in] p_load Surface pressure in model units.
        void add_load(Pressure p_load);
        /// Fixes the Cartesian coordinates of a node set.
        /// @param[in] p_boundary Instance and node set to fix.
        void add_boundary(BoundaryCondition p_boundary);
        /// Adds a reference point in the undeformed configuration.
        /// @param[in] p_reference Reference point in model coordinates.
        /// @return Zero-based reference point index.
        int add_reference_point(ReferencePoint p_reference);
        /// Couples a node set to an existing reference point.
        /// @param[in] p_constraint Instance, node set and reference point index.
        void add_constraint(Couple p_constraint);
    };
} // namespace torchfea
