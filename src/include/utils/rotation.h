#pragma once

#include <torch/types.h>

#include <span>
#include <tuple>

namespace torchfea
{
    /// Returns the matrix S such that S @ v is vector cross v.
    [[nodiscard]] torch::Tensor skew_symmetric(const torch::Tensor &p_vector);

    /// Evaluates an even-angle series and its first two derivatives in t.
    [[nodiscard]] std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    _series(const torch::Tensor &p_t, std::span<const double> p_coefficients);

    /// Returns the Hamilton product, broadcasting over leading dimensions.
    [[nodiscard]] torch::Tensor _quaternion_product(const torch::Tensor &p_left, const torch::Tensor &p_right);

    /// Stores one active 3-D rotation as a normalized scalar-first quaternion.
    class Rotation
    {
    public:
        /// Normalizes a four-component, scalar-first quaternion.
        explicit Rotation(const torch::Tensor &p_quaternion);

        /// Creates a rotation from scalar-first [w, x, y, z].
        [[nodiscard]] static Rotation from_quaternion(const torch::Tensor &p_quaternion);
        /// Creates a rotation from axis times angle in radians.
        [[nodiscard]] static Rotation from_rotvec(const torch::Tensor &p_rotation_vector);
        /// Creates a rotation from a proper orthogonal 3x3 matrix.
        [[nodiscard]] static Rotation from_matrix(const torch::Tensor &p_matrix);
        /// Creates a rotation from XYZ roll, pitch and yaw.
        [[nodiscard]] static Rotation from_euler(const torch::Tensor &p_angles, bool p_degrees = false);

        /// Returns an independent copy of the canonical unit quaternion.
        [[nodiscard]] torch::Tensor as_quaternion() const;
        /// Returns the active 3x3 rotation matrix.
        [[nodiscard]] torch::Tensor as_matrix() const;
        /// Returns the principal rotation vector in radians.
        [[nodiscard]] torch::Tensor as_rotvec() const;
        /// Returns XYZ angles, choosing roll zero at gimbal lock.
        [[nodiscard]] torch::Tensor as_euler(bool p_degrees = false) const;

        /// Returns R, dR/dz and d²R/dz² with derivative axes last.
        [[nodiscard]] static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
        matrix_derivatives(const torch::Tensor &p_rotation_vector);
        /// Returns the inverse rotation.
        [[nodiscard]] Rotation inverse() const;
        /// Composes self with other, applying other first.
        [[nodiscard]] Rotation compose(const Rotation &p_other) const;
        /// Rotates vectors stored along the last axis.
        [[nodiscard]] torch::Tensor apply(const torch::Tensor &p_vector) const;

    private:
        torch::Tensor m_quaternion;
    };
} // namespace torchfea
