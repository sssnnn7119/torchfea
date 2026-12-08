#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Represents a rotation with a normalized scalar-first quaternion.
    class Rotation
    {
      public:
        /// Normalizes the supplied quaternion and selects its principal representative.
        /// @param[in] p_quaternion Four scalar-first quaternion components.
        explicit Rotation(const Tensor &p_quaternion);
        /// Builds a rotation from scalar-first quaternion components.
        /// @param[in] p_quaternion Four quaternion components.
        /// @return Normalized rotation.
        static Rotation from_quaternion(const Tensor &p_quaternion);
        /// Builds a rotation from exponential-map coordinates.
        /// @param[in] p_rotation_vector Three rotation components in radians.
        /// @return Rotation represented by the supplied vector.
        static Rotation from_rotvec(const Tensor &p_rotation_vector);
        /// Builds a rotation from a Cartesian rotation matrix.
        /// @param[in] p_matrix Three-by-three rotation matrix.
        /// @return Rotation represented by the supplied matrix.
        static Rotation from_matrix(const Tensor &p_matrix);
        /// Builds a rotation from roll, pitch and yaw.
        /// @param[in] p_angles Three Euler angles.
        /// @param[in] p_degrees Whether the angles are in degrees.
        /// @return Rotation represented by the supplied angles.
        static Rotation from_euler(const Tensor &p_angles, bool p_degrees = false);

        /// Returns the scalar-first quaternion.
        /// @return Copy of the normalized quaternion.
        Tensor as_quaternion() const;
        /// Returns the corresponding Cartesian rotation matrix.
        /// @return Three-by-three rotation matrix.
        Tensor as_matrix() const;
        /// Returns the principal exponential-map coordinates.
        /// @return Three rotation components in radians.
        Tensor as_rotvec() const;
        /// Returns the equivalent roll, pitch and yaw.
        /// @param[in] p_degrees Whether to report angles in degrees.
        /// @return Three Euler angles.
        Tensor as_euler(bool p_degrees = false) const;

        /// Reverses this rotation.
        /// @return Inverse rotation.
        Rotation inverse() const;
        /// Applies another rotation before this rotation.
        /// @param[in] p_other First rotation in the composition.
        /// @return Composed rotation.
        Rotation compose(const Rotation &p_other) const;
        /// Rotates row vectors in Cartesian coordinates.
        /// @param[in] p_vector Tensor whose final axis contains the vector components.
        /// @return Rotated vectors with the same shape.
        Tensor apply(const Tensor &p_vector) const;

        /// Evaluates a rotation matrix and its analytic rotation-vector derivatives.
        /// @param[in] p_z Exponential-map rotation coordinates.
        /// @return Matrix, Jacobian and Hessian with derivative axes last.
        static std::tuple<Tensor, Tensor, Tensor> matrix_derivatives(const Tensor &p_z);

      private:
        Tensor m_quaternion; ///< Scalar-first normalized quaternion.
    };

    /// Evaluates Rodrigues rotation with a smooth limit at zero angle.
    /// @param[in] p_rotation_vector Three exponential-map rotation coordinates.
    /// @return Rotation matrix.
    Tensor rotation(const Tensor &p_rotation_vector);
    /// Transforms row vectors from a part's local frame to assembly coordinates.
    Tensor placed_nodes(const Tensor &p_nodes, const std::optional<Tensor> &p_rotation,
                        const std::optional<Tensor> &p_translation);
    /// Returns R and its analytic first and second derivatives with the derivative axes last.
    ///
    /// @param[in] p_z Z.
    /// @return R and its analytic first and second derivatives with the derivative axes last.
    std::tuple<Tensor, Tensor, Tensor> rotation_derivatives(const Tensor &p_z);
} // namespace torchfea
