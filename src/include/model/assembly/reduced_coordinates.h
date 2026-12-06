#pragma once
#include "model/assembly/snapshot.h"
#include "types/sparse.h"
#include <array>
namespace torchfea
{
    class BaseLoad;

    /// Stores expanded nodal positions and the derivatives of the coordinate map.
    struct Kinematics
    {
        Tensor m_position;
        Sparse m_jacobian;
        // Per RP and rotation component pair: second derivative of the rotation.
        using RotationHessian = std::array<Eigen::Matrix3d, 9>;
        std::vector<RotationHessian> m_rotation_hessians;
    };

    class ReducedCoordinates
    {
        friend class Potential;
        std::shared_ptr<const Part> m_part;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<int> m_owner, m_fixed, m_dof;
        std::vector<int64_t> m_rgc_remain;
        Tensor m_rgc_remain_index, m_reference_rows, m_reference_load_columns, m_fixed_coupled_dofs;
        std::vector<Tensor> m_coupled_nodes, m_centers;

        /// Allocates the redundant coordinates of the placed mesh and reference points.
        /// @param[in] p_instance Placed mesh whose nodes own Cartesian coordinates.
        /// @param[in] p_references Reference points owning translation and rotation coordinates.
        ReducedCoordinates(const Instance &p_instance, const std::vector<ReferencePoint> &p_references);
        /// Resolves active objects and builds the gather and scatter maps for the independent DOFs.
        /// @param[in] p_assembly AssemblySnapshot whose objects have been initialized.
        /// @param[in] p_loads Concrete load objects in assembly order.
        void define_required_dofs(const AssemblySnapshot &p_assembly,
                                  const std::vector<std::unique_ptr<BaseLoad>> &p_loads);
        /// Expands independent coordinates into the full coordinate vector.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Full coordinate vector, including constrained components.
        Tensor expanded(const Tensor &p_gc) const;

      public:
        /// Counts the independent generalized coordinates.
        /// @return Number of free degrees of freedom.
        int size() const;
        /// Builds the index map from full to independent coordinates.
        ///
        /// @return Index map from full to independent coordinates.
        Tensor full_to_reduced() const
        {
            return at::tensor(m_dof, at::kLong);
        }
        /// Returns the reduced residual of the concentrated forces and moments.
        ///
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Reduced residual of the concentrated forces and moments.
        Tensor reference_load_residual(const Tensor &p_loads) const;
        /// Indexes free nodes and coupled nodes in the assembly.
        /// @param[in] p_model AssemblySnapshot from which the coordinate layout is built.
        explicit ReducedCoordinates(const AssemblySnapshot &p_model);
        /// Maps the reduced state to nodal positions.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Nodal positions and requested derivatives.
        Kinematics evaluate(const Vector &p_generalized_coordinates, bool p_derivatives) const;
        /// Expands generalized coordinates using tensor operations that retain shape and state derivatives.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @return Cartesian nodal displacement in mesh order.
        Tensor displacement(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Reconstructs the individual redundant coordinate fields.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @return Individual redundant coordinate fields.
        std::vector<Tensor> redundant(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Gathers the independent components of the redundant fields.
        ///
        /// @param[in] p_fields Fields.
        /// @return Independent components of the redundant fields.
        Tensor reduced(at::TensorList p_fields) const;
        /// Contracts nodal forces with the second derivative of the rigid motion.
        /// @param[in] p_kinematics Current coordinate map and its rotational curvature.
        /// @param[in] p_force Full nodal residual in component order.
        /// @return Geometric stiffness contribution in reduced coordinates.
        Sparse curvature(const Kinematics &p_kinematics, const Vector &p_force) const;
    };

} // namespace torchfea
