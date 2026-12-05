#pragma once
#include "model/assembly.h"
#include "model/assembly/kinematics.h"
namespace torchfea
{
    class ReducedCoordinates
    {
        const Assembly &m_assembly;
        std::vector<int> m_free_start, m_owner;
        int m_rp_start = 0;

      public:
        /// Counts the independent generalized coordinates.
        /// @return Number of free degrees of freedom.
        int size() const;
        /// Indexes free nodes and coupled nodes in the assembly.
        /// @param[in] p_model Assembly borrowed throughout the lifetime of the reduction.
        explicit ReducedCoordinates(const Assembly &p_model);
        /// Maps the reduced state to nodal positions.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Nodal positions and requested derivatives.
        Kinematics evaluate(const Vector &p_generalized_coordinates, bool p_derivatives) const;
        /// Expands generalized coordinates using tensor operations that retain shape and state derivatives.
        Tensor displacement(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Contracts nodal forces with the second derivative of the rigid motion.
        /// @param[in] p_kinematics Current coordinate map and its rotational curvature.
        /// @param[in] p_force Full nodal residual in component order.
        /// @return Geometric stiffness contribution in reduced coordinates.
        Sparse curvature(const Kinematics &p_kinematics, const Vector &p_force) const;
    };

} // namespace torchfea
