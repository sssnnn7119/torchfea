#include "utils/rotation.h"

#include <algorithm>
#include <array>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;

    torch::Tensor skew_symmetric(const torch::Tensor &p_vector)
    {
        const auto zero = torch::zeros_like(p_vector[0]);
        return torch::stack({
            torch::stack({zero, -p_vector[2], p_vector[1]}),
            torch::stack({p_vector[2], zero, -p_vector[0]}),
            torch::stack({-p_vector[1], p_vector[0], zero}),
        });
    }

    /// Evaluates an even-angle series and its first two derivatives in t.
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _series(const torch::Tensor &p_t,
                                                                    std::span<const double> p_coefficients)
    {
        const auto coeff =
            torch::tensor(at::ArrayRef<double>(p_coefficients.data(), p_coefficients.size()), p_t.options());
        const auto n = torch::arange(coeff.numel(), p_t.options());
        const auto powers = torch::cat(
            {torch::ones_like(p_t).reshape({1}), p_t.reshape({1}), torch::pow(p_t, n.slice(0, 2))});
        return {
            coeff.matmul(powers),
            (coeff.slice(0, 1) * n.slice(0, 1)).matmul(powers.slice(0, 0, -1)),
            (coeff.slice(0, 2) * n.slice(0, 2) * (n.slice(0, 2) - 1)).matmul(powers.slice(0, 0, -2)),
        };
    }

    namespace
    {
        /// Unpacks a LibTorch tensor list for a fixed-size structured binding.
        template <std::size_t Size>
        std::array<torch::Tensor, Size> unpack(const std::vector<torch::Tensor> &p_values)
        {
            TORCH_CHECK(p_values.size() == Size, "Unexpected number of tensors");
            std::array<torch::Tensor, Size> values;
            std::copy(p_values.begin(), p_values.end(), values.begin());
            return values;
        }

        /// Evaluates the 24 Taylor coefficients (-1)^n / (2n + offset)!.
        std::array<double, 24> series_coefficients(int p_offset)
        {
            std::array<double, 24> coefficients{};
            for (int n = 0; n < 24; ++n)
            {
                long double factorial = 1;
                for (int i = 2; i <= 2 * n + p_offset; ++i)
                {
                    factorial *= i;
                }
                coefficients[n] = (n % 2 == 0 ? 1.0 : -1.0) / static_cast<double>(factorial);
            }
            return coefficients;
        }

        // Python _SIN_OVER_ANGLE and _ONE_MINUS_COS (reserved spellings in C++).
        const auto SIN_OVER_ANGLE = series_coefficients(1);
        const auto ONE_MINUS_COS = series_coefficients(2);

        /// Returns a scalar-first unit quaternion for a rotation vector.
        torch::Tensor _quaternion_value(const torch::Tensor &p_z)
        {
            const auto angle_squared = p_z.matmul(p_z);
            if ((angle_squared < 1e-10).item<bool>())
            {
                const auto scalar = 1 - angle_squared / 8 + angle_squared.pow(2) / 384;
                const auto scale = 0.5 - angle_squared / 48 + angle_squared.pow(2) / 3840;
                return torch::cat({scalar.reshape({1}), scale * p_z});
            }
            const auto half_angle = 0.5 * torch::sqrt(angle_squared);
            return torch::cat({torch::cos(half_angle).reshape({1}),
                               0.5 * torch::sinc(half_angle / std::numbers::pi) * p_z});
        }

        /// Returns the principal rotation vector of a scalar-first unit quaternion.
        torch::Tensor _quaternion_log_value(const torch::Tensor &p_q)
        {
            const auto w = p_q[0];
            const auto v = p_q.slice(0, 1);
            const auto s2 = v.matmul(v);
            torch::Tensor factor;
            if ((s2 < 1.0e-10).item<bool>())
            {
                factor = 2 / w - 2 * s2 / (3 * w.pow(3)) + 2 * s2.pow(2) / (5 * w.pow(5));
            }
            else
            {
                const auto s = torch::sqrt(s2);
                factor = 2 * torch::atan2(s, w) / s;
            }
            return factor * v;
        }

        /// Converts integer inputs to the default floating type and validates shape and finiteness.
        torch::Tensor _vector(const torch::Tensor &p_value, int64_t p_length, const std::string &p_name)
        {
            auto tensor = p_value;
            if (!tensor.is_floating_point())
            {
                tensor = tensor.to(c10::get_default_dtype_as_scalartype());
            }
            if (tensor.sizes() != at::IntArrayRef{p_length} || !torch::isfinite(tensor).all().item<bool>())
            {
                throw std::invalid_argument(p_name + " must contain " + std::to_string(p_length) +
                                            " finite numbers.");
            }
            return tensor;
        }
    }  // namespace

    /// Returns the Hamilton product, broadcasting over leading dimensions.
    torch::Tensor _quaternion_product(const torch::Tensor &p_left, const torch::Tensor &p_right)
    {
        const auto [left_vector, right_vector] =
            unpack<2>(torch::broadcast_tensors({p_left.slice(-1, 1), p_right.slice(-1, 1)}));
        return torch::cat(
            {
                p_left.slice(-1, 0, 1) * p_right.slice(-1, 0, 1) - (left_vector * right_vector).sum(-1, true),
                p_left.slice(-1, 0, 1) * p_right.slice(-1, 1) +
                    p_right.slice(-1, 0, 1) * p_left.slice(-1, 1) +
                    torch::cross(left_vector, right_vector, -1),
            },
            -1);
    }

    Rotation::Rotation(const torch::Tensor &p_quaternion)
    {
        if (p_quaternion.sizes() != at::IntArrayRef{4} || !torch::isfinite(p_quaternion).all().item<bool>())
        {
            throw std::invalid_argument("quaternion must contain four finite numbers.");
        }
        const auto norm = torch::linalg_vector_norm(p_quaternion);
        if ((norm == 0).item<bool>())
        {
            throw std::invalid_argument("quaternion must have a finite nonzero norm.");
        }
        const auto unit = p_quaternion / norm;
        this->m_quaternion = torch::where(unit[0] < 0, -unit, unit);
    }

    Rotation Rotation::from_quaternion(const torch::Tensor &p_quaternion)
    {
        return Rotation(_vector(p_quaternion, 4, "quaternion"));
    }

    Rotation Rotation::from_rotvec(const torch::Tensor &p_rotation_vector)
    {
        const auto z = _vector(p_rotation_vector, 3, "rotation_vector");
        return Rotation(_quaternion_value(z));
    }

    Rotation Rotation::from_matrix(const torch::Tensor &p_matrix)
    {
        auto r = p_matrix;
        if (!r.is_floating_point())
        {
            r = r.to(c10::get_default_dtype_as_scalartype());
        }
        if (r.sizes() != at::IntArrayRef{3, 3} || !torch::isfinite(r).all().item<bool>())
        {
            throw std::invalid_argument("matrix must be a finite 3x3 rotation matrix.");
        }
        const auto eye = torch::eye(3, r.options());
        if (!torch::allclose(r.t().matmul(r), eye, 1e-6, 1e-6) ||
            !torch::allclose(torch::linalg_det(r), torch::tensor(1.0, r.options()), 1e-6, 1e-6))
        {
            throw std::invalid_argument("matrix must be orthogonal with determinant +1.");
        }

        const auto trace = torch::trace(r);
        torch::Tensor q;
        if ((trace > 0).item<bool>())
        {
            const auto scale = 2 * torch::sqrt(1 + trace);
            q = torch::stack({scale / 4,
                              (r[2][1] - r[1][2]) / scale,
                              (r[0][2] - r[2][0]) / scale,
                              (r[1][0] - r[0][1]) / scale});
        }
        else if ((r[0][0] >= r[1][1]).item<bool>() && (r[0][0] >= r[2][2]).item<bool>())
        {
            const auto scale = 2 * torch::sqrt(1 + r[0][0] - r[1][1] - r[2][2]);
            q = torch::stack({(r[2][1] - r[1][2]) / scale,
                              scale / 4,
                              (r[0][1] + r[1][0]) / scale,
                              (r[0][2] + r[2][0]) / scale});
        }
        else if ((r[1][1] >= r[2][2]).item<bool>())
        {
            const auto scale = 2 * torch::sqrt(1 - r[0][0] + r[1][1] - r[2][2]);
            q = torch::stack({(r[0][2] - r[2][0]) / scale,
                              (r[0][1] + r[1][0]) / scale,
                              scale / 4,
                              (r[1][2] + r[2][1]) / scale});
        }
        else
        {
            const auto scale = 2 * torch::sqrt(1 - r[0][0] - r[1][1] + r[2][2]);
            q = torch::stack({(r[1][0] - r[0][1]) / scale,
                              (r[0][2] + r[2][0]) / scale,
                              (r[1][2] + r[2][1]) / scale,
                              scale / 4});
        }
        return Rotation(q);
    }

    Rotation Rotation::from_euler(const torch::Tensor &p_angles, bool p_degrees)
    {
        auto xyz = _vector(p_angles, 3, "angles");
        if (p_degrees)
        {
            xyz = torch::deg2rad(xyz);
        }
        const auto half = xyz / 2;
        const auto [sx, sy, sz] = unpack<3>(torch::sin(half).unbind());
        const auto [cx, cy, cz] = unpack<3>(torch::cos(half).unbind());
        return Rotation(torch::stack({cx * cy * cz + sx * sy * sz,
                                      sx * cy * cz - cx * sy * sz,
                                      cx * sy * cz + sx * cy * sz,
                                      cx * cy * sz - sx * sy * cz}));
    }

    torch::Tensor Rotation::as_quaternion() const
    {
        return this->m_quaternion.clone();
    }

    torch::Tensor Rotation::as_matrix() const
    {
        const auto w = this->m_quaternion[0];
        const auto v = this->m_quaternion.slice(0, 1);
        const auto eye = torch::eye(3, v.options());
        return (w * w - v.matmul(v)) * eye + 2 * torch::outer(v, v) + 2 * w * skew_symmetric(v);
    }

    torch::Tensor Rotation::as_rotvec() const
    {
        return _quaternion_log_value(this->m_quaternion);
    }

    torch::Tensor Rotation::as_euler(bool p_degrees) const
    {
        const auto r = this->as_matrix();
        const auto cos_pitch = torch::hypot(r[0][0], r[1][0]);
        const auto pitch = torch::atan2(-r[2][0], cos_pitch);
        torch::Tensor roll;
        torch::Tensor yaw;
        if ((cos_pitch < 1e-7).item<bool>())
        {
            roll = pitch.new_zeros({});
            yaw = torch::atan2(-r[0][1], r[1][1]);
        }
        else
        {
            roll = torch::atan2(r[2][1], r[2][2]);
            yaw = torch::atan2(r[1][0], r[0][0]);
        }
        const auto angles = torch::stack({roll, pitch, yaw});
        return p_degrees ? torch::rad2deg(angles) : angles;
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> Rotation::matrix_derivatives(
        const torch::Tensor &p_rotation_vector)
    {
        const auto z = p_rotation_vector;
        const auto t = z.matmul(z);
        const auto [a, a_t, a_tt] = _series(t, SIN_OVER_ANGLE);
        const auto [b, b_t, b_tt] = _series(t, ONE_MINUS_COS);
        const auto s = skew_symmetric(z);
        const auto s2 = s.matmul(s);
        const auto eye = torch::eye(3, z.options());
        auto basis = torch::zeros({3, 3, 3}, z.options());
        basis.index_put_({0, 1, 2}, -1);
        basis.index_put_({0, 2, 1}, 1);
        basis.index_put_({1, 0, 2}, 1);
        basis.index_put_({1, 2, 0}, -1);
        basis.index_put_({2, 0, 1}, -1);
        basis.index_put_({2, 1, 0}, 1);
        const auto ds2 = basis.matmul(s) + s.matmul(basis);
        const auto rotation = eye + a * s + b * s2;
        const auto first = (2 * a_t * z.index({Slice(), None, None}) * s + a * basis +
                            2 * b_t * z.index({Slice(), None, None}) * s2 + b * ds2)
                               .permute({1, 2, 0});
        const auto second =
            ((2 * a_t * eye + 4 * a_tt * torch::outer(z, z)).index({Slice(), Slice(), None, None}) * s +
             2 * a_t *
                 (z.index({Slice(), None, None, None}) * basis.index({None}) +
                  z.index({None, Slice(), None, None}) * basis.index({Slice(), None})) +
             (2 * b_t * eye + 4 * b_tt * torch::outer(z, z)).index({Slice(), Slice(), None, None}) * s2 +
             2 * b_t *
                 (z.index({Slice(), None, None, None}) * ds2.index({None}) +
                  z.index({None, Slice(), None, None}) * ds2.index({Slice(), None})) +
             b * (basis.index({Slice(), None}).matmul(basis.index({None})) +
                  basis.index({None}).matmul(basis.index({Slice(), None}))))
                .permute({2, 3, 0, 1});
        return {rotation, first, second};
    }

    Rotation Rotation::inverse() const
    {
        return Rotation(this->m_quaternion * torch::tensor({1, -1, -1, -1}, this->m_quaternion.options()));
    }

    Rotation Rotation::compose(const Rotation &p_other) const
    {
        return Rotation(_quaternion_product(this->m_quaternion, p_other.m_quaternion));
    }

    torch::Tensor Rotation::apply(const torch::Tensor &p_vector) const
    {
        const auto value = p_vector.to(this->m_quaternion.options());
        if (value.dim() == 0 || value.size(-1) != 3)
        {
            throw std::invalid_argument("vector must have a final dimension of length 3.");
        }
        return value.matmul(this->as_matrix().t());
    }
}  // namespace torchfea
