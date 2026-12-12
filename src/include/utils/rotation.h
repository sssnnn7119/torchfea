#pragma once

#include <torch/types.h>

#include <span>
#include <tuple>

namespace torchfea
{
    /// Returns the matrix S such that S @ v is vector cross v.
    ///
    /// @param[in] p_vector Vector components along the last tensor axis.
    /// @return Skew matrix whose product with a vector gives the cross product.
    [[nodiscard]] torch::Tensor skew_symmetric(const torch::Tensor &p_vector);

    /// Evaluates an even-angle series and its first two derivatives in t.
    ///
    /// @param[in] p_t Squared rotation angle in radians squared.
    /// @param[in] p_coefficients Polynomial coefficients in ascending order of power.
    /// @return Polynomial value and its first and second derivatives with respect to p_t.
    [[nodiscard]] std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _series(
        const torch::Tensor &p_t, std::span<const double> p_coefficients);

    /// Returns the Hamilton product, broadcasting over leading dimensions.
    ///
    /// @param[in] p_left Left scalar-first quaternion operand.
    /// @param[in] p_right Right scalar-first quaternion operand.
    /// @return Scalar-first Hamilton product, broadcast over the leading axes.
    [[nodiscard]] torch::Tensor _quaternion_product(const torch::Tensor &p_left,
                                                    const torch::Tensor &p_right);

    /// Stores one active 3-D rotation as a normalized scalar-first quaternion.
    class Rotation
    {
    public:
        /// Normalizes a four-component, scalar-first quaternion.
        ///
        /// @param[in] p_quaternion Four components in scalar-first [w, x, y, z] order.
        explicit Rotation(const torch::Tensor &p_quaternion);

        /// Creates a rotation from scalar-first [w, x, y, z].
        ///
        /// @param[in] p_quaternion Four components in scalar-first [w, x, y, z] order.
        /// @return Rotation represented by the normalized input quaternion.
        [[nodiscard]] static Rotation from_quaternion(const torch::Tensor &p_quaternion);

        /// Creates a rotation from axis times angle in radians.
        ///
        /// @param[in] p_rotation_vector Rotation axis times angle in radians, with three components.
        /// @return Rotation about the supplied axis through the supplied angle.
        [[nodiscard]] static Rotation from_rotvec(const torch::Tensor &p_rotation_vector);

        /// Creates a rotation from a proper orthogonal 3x3 matrix.
        ///
        /// @param[in] p_matrix Proper orthogonal rotation matrix [3, 3].
        /// @return Rotation corresponding to the active rotation matrix.
        [[nodiscard]] static Rotation from_matrix(const torch::Tensor &p_matrix);

        /// Creates a rotation from XYZ roll, pitch and yaw.
        ///
        /// @param[in] p_angles Euler angles in xyz order.
        /// @param[in] p_degrees Use degrees when true and radians otherwise.
        /// @return Rotation corresponding to the supplied xyz angles.
        [[nodiscard]] static Rotation from_euler(const torch::Tensor &p_angles, bool p_degrees = false);

        /// Returns an independent copy of the canonical unit quaternion.
        ///
        /// @return Independent copy of the normalized scalar-first quaternion.
        [[nodiscard]] torch::Tensor as_quaternion() const;

        /// Returns the active 3x3 rotation matrix.
        ///
        /// @return Active rotation matrix [3, 3].
        [[nodiscard]] torch::Tensor as_matrix() const;

        /// Returns the principal rotation vector in radians.
        ///
        /// @return Principal rotation vector [3] in radians.
        [[nodiscard]] torch::Tensor as_rotvec() const;

        /// Returns XYZ angles, choosing roll zero at gimbal lock.
        ///
        /// @param[in] p_degrees Use degrees when true and radians otherwise.
        /// @return Roll, pitch and yaw in the requested angular unit.
        [[nodiscard]] torch::Tensor as_euler(bool p_degrees = false) const;

        /// Differentiates the active rotation matrix with respect to its rotation vector.
        ///
        /// @param[in] p_rotation_vector Three axis-angle components in radians.
        /// @return Rotation matrix R [3, 3], dR/dz [3, 3, 3] and d²R/dz² [3, 3, 3, 3].
        ///     The derivative axes come last.
        [[nodiscard]] static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> matrix_derivatives(
            const torch::Tensor &p_rotation_vector);

        /// Returns the inverse rotation.
        ///
        /// @return Inverse of the stored rotation.
        [[nodiscard]] Rotation inverse() const;

        /// Composes self with other, applying other first.
        ///
        /// @param[in] p_other Rotation applied before this rotation.
        /// @return Product of this rotation with p_other.
        [[nodiscard]] Rotation compose(const Rotation &p_other) const;

        /// Rotates vectors stored along the last axis.
        ///
        /// @param[in] p_vector Vector components along the last tensor axis.
        /// @return Rotated vectors with the same coordinate-axis convention as p_vector.
        [[nodiscard]] torch::Tensor apply(const torch::Tensor &p_vector) const;

    private:
        /// Normalized scalar-first quaternion [w, x, y, z].
        torch::Tensor m_quaternion;
    };
}  // namespace torchfea
