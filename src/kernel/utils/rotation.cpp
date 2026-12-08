#include "utils/rotation.h"
#include <torch/library.h>
#include <array>
#include <cmath>
#include <numbers>

namespace torchfea
{
    namespace
    {
        /// Builds the skew-symmetric cross-product matrix.
        ///
        /// @param[in] p_vector Vector.
        /// @return Skew-symmetric cross-product matrix.
        Tensor skew(const Tensor &p_vector)
        {
            const auto x = p_vector[0], y = p_vector[1], z = p_vector[2], zero = at::zeros_like(x);
            return at::stack({zero, -z, y, z, zero, -x, -y, x, zero}).reshape({3, 3});
        }

        /// Normalizes a quaternion.
        ///
        /// @param[in] p_q Quaternion representing the rotation.
        /// @return Unit quaternion with the same rotation.
        Tensor normalized(const Tensor &p_q)
        {
            TORCH_CHECK_VALUE(p_q.sizes() == at::IntArrayRef({4}) && p_q.isfinite().all().item<bool>(),
                              "quaternion must contain four finite numbers.");
            auto norm = at::linalg_vector_norm(p_q);
            TORCH_CHECK_VALUE(norm.item<double>() != 0, "quaternion must have a finite nonzero norm.");
            const auto unit = p_q / norm;
            return at::where(unit[0] < 0, -unit, unit);
        }

        /// Converts a rotation vector to a quaternion.
        ///
        /// @param[in] p_z Z.
        /// @return Rotation quaternion in scalar-first order.
        Tensor from_rotvec(const Tensor &p_z)
        {
            const auto t = p_z.dot(p_z);
            if (t.item<double>() < 1e-10)
                return at::cat(
                    {(1 - t / 8 + t.square() / 384).reshape({1}), (0.5 - t / 48 + t.square() / 3840) * p_z});
            const auto half = t.sqrt() / 2;
            return at::cat({half.cos().reshape({1}), 0.5 * at::sinc(half / std::numbers::pi) * p_z});
        }

        /// Converts a quaternion to a rotation matrix.
        ///
        /// @param[in] p_q Quaternion representing the rotation.
        /// @return Three-by-three rotation matrix.
        Tensor as_matrix(const Tensor &p_q)
        {
            const auto w = p_q[0], v = p_q.slice(0, 1);
            return (w.square() - v.dot(v)) * at::eye(3, v.options()) + 2 * v.outer(v) + 2 * w * skew(v);
        }

        /// Converts a quaternion to a rotation vector.
        ///
        /// @param[in] p_q Quaternion representing the rotation.
        /// @return Axis-angle rotation vector in radians.
        Tensor as_rotvec(const Tensor &p_q)
        {
            const auto w = p_q[0], v = p_q.slice(0, 1), t = v.dot(v);
            if (t.item<double>() < 1e-10)
                return (2 / w - 2 * t / (3 * w.pow(3)) + 2 * t.square() / (5 * w.pow(5))) * v;
            const auto s = t.sqrt();
            return (2 * at::atan2(s, w) / s) * v;
        }

        /// Converts a rotation matrix to a quaternion.
        ///
        /// @param[in] p_r R.
        /// @return Rotation quaternion in scalar-first order.
        Tensor from_matrix(const Tensor &p_r)
        {
            TORCH_CHECK_VALUE(p_r.sizes() == at::IntArrayRef({3, 3}) && p_r.isfinite().all().item<bool>(),
                              "matrix must be a finite 3x3 rotation matrix.");
            TORCH_CHECK_VALUE(at::allclose(p_r.t().mm(p_r), at::eye(3, p_r.options()), 1e-6, 1e-6) &&
                                  at::allclose(at::linalg_det(p_r), at::ones({}, p_r.options()), 1e-6, 1e-6),
                              "matrix must be orthogonal with determinant +1.");
            auto trace = p_r.trace();
            if (trace.item<double>() > 0)
            {
                const auto s = 2 * (1 + trace).sqrt();
                return at::stack({s / 4, (p_r[2][1] - p_r[1][2]) / s, (p_r[0][2] - p_r[2][0]) / s,
                                  (p_r[1][0] - p_r[0][1]) / s});
            }
            const int axis = p_r.diag().argmax().item<int>(), j = (axis + 1) % 3, k = (axis + 2) % 3;
            const auto s = 2 * (1 + p_r[axis][axis] - p_r[j][j] - p_r[k][k]).sqrt();
            std::array<Tensor, 4> q;
            q[0] = (p_r[k][j] - p_r[j][k]) / s;
            q[axis + 1] = s / 4;
            q[j + 1] = (p_r[axis][j] + p_r[j][axis]) / s;
            q[k + 1] = (p_r[axis][k] + p_r[k][axis]) / s;
            return at::stack(q);
        }

        /// Converts Euler angles to a quaternion.
        ///
        /// @param[in] p_angles Euler angles in the requested axis order.
        /// @param[in] p_degrees Whether the angular input or output is in degrees.
        /// @return Rotation quaternion in scalar-first order.
        Tensor from_euler(const Tensor &p_angles, bool p_degrees)
        {
            const auto half = (p_degrees ? at::deg2rad(p_angles) : p_angles) / 2;
            const auto s = half.sin(), c = half.cos();
            return at::stack(
                {c[0] * c[1] * c[2] + s[0] * s[1] * s[2], s[0] * c[1] * c[2] - c[0] * s[1] * s[2],
                 c[0] * s[1] * c[2] + s[0] * c[1] * s[2], c[0] * c[1] * s[2] - s[0] * s[1] * c[2]});
        }

        /// Converts a quaternion to Euler angles.
        ///
        /// @param[in] p_q Quaternion representing the rotation.
        /// @param[in] p_degrees Whether the angular input or output is in degrees.
        /// @return Euler angles in the requested axis sequence and units.
        Tensor as_euler(const Tensor &p_q, bool p_degrees)
        {
            const auto r = as_matrix(p_q);
            const auto c = at::hypot(r[0][0], r[1][0]), pitch = at::atan2(-r[2][0], c);
            const bool locked = c.item<double>() < 1e-7;
            const auto roll = locked ? at::zeros_like(pitch) : at::atan2(r[2][1], r[2][2]);
            const auto yaw = locked ? at::atan2(-r[0][1], r[1][1]) : at::atan2(r[1][0], r[0][0]);
            const auto xyz = at::stack({roll, pitch, yaw});
            return p_degrees ? at::rad2deg(xyz) : xyz;
        }

        /// Composes two quaternion rotations.
        ///
        /// @param[in] p_left Left operand in rotation composition.
        /// @param[in] p_right Right operand in rotation composition.
        /// @return Quaternion representing the composed rotation.
        Tensor product(const Tensor &p_left, const Tensor &p_right)
        {
            const auto a = p_left.slice(0, 1), b = p_right.slice(0, 1);
            return at::cat({(p_left[0] * p_right[0] - a.dot(b)).view({1}),
                            p_left[0] * b + p_right[0] * a + at::cross(a, b, 0)});
        }

        // Evaluate the 24-term even Taylor series and its first two derivatives in |z|².
        /// Evaluates the even Taylor series and its first two derivatives.
        ///
        /// @param[in] p_t T.
        /// @param[in] p_offset Offset.
        /// @return Series value, first derivative and second derivative.
        std::array<Tensor, 3> series(const Tensor &p_t, int p_offset)
        {
            std::array<double, 24> coefficients;
            for (size_t n = 0; n < coefficients.size(); ++n)
                coefficients[n] = (n % 2 ? -1.0 : 1.0) / std::tgamma(2 * n + p_offset + 1);
            const auto options = p_t.options();
            const auto coeff = at::tensor(at::ArrayRef<double>(coefficients), at::kDouble).to(options);
            const auto n = at::arange(24, options);
            const auto powers =
                at::cat({at::ones({1}, options), p_t.reshape({1}), at::pow(p_t, n.slice(0, 2))});
            return {coeff.dot(powers), (coeff * n).slice(0, 1).dot(powers.narrow(0, 0, 23)),
                    (coeff * n * (n - 1)).slice(0, 2).dot(powers.narrow(0, 0, 22))};
        }
    } // namespace

    Rotation::Rotation(const Tensor &p_quaternion) : m_quaternion(normalized(p_quaternion)) {}

    Rotation Rotation::from_quaternion(const Tensor &p_quaternion) { return Rotation(p_quaternion); }

    Rotation Rotation::from_rotvec(const Tensor &p_rotation_vector)
    {
        return Rotation(torchfea::from_rotvec(p_rotation_vector));
    }

    Rotation Rotation::from_matrix(const Tensor &p_matrix)
    {
        return Rotation(torchfea::from_matrix(p_matrix));
    }

    Rotation Rotation::from_euler(const Tensor &p_angles, bool p_degrees)
    {
        return Rotation(torchfea::from_euler(p_angles, p_degrees));
    }

    Tensor Rotation::as_quaternion() const { return this->m_quaternion.clone(); }

    Tensor Rotation::as_matrix() const { return torchfea::as_matrix(this->m_quaternion); }

    Tensor Rotation::as_rotvec() const { return torchfea::as_rotvec(this->m_quaternion); }

    Tensor Rotation::as_euler(bool p_degrees) const { return torchfea::as_euler(this->m_quaternion, p_degrees); }

    Rotation Rotation::inverse() const
    {
        return Rotation(this->m_quaternion * at::tensor({1., -1., -1., -1.}, this->m_quaternion.options()));
    }

    Rotation Rotation::compose(const Rotation &p_other) const
    {
        return Rotation(product(this->m_quaternion, p_other.m_quaternion));
    }

    Tensor Rotation::apply(const Tensor &p_vector) const
    {
        return p_vector.to(this->m_quaternion).matmul(this->as_matrix().t());
    }

    Tensor rotation(const Tensor &p_rotation_vector)
    {
        return Rotation::from_rotvec(p_rotation_vector).as_matrix();
    }

    std::tuple<Tensor, Tensor, Tensor> Rotation::matrix_derivatives(const Tensor &p_z)
    {
        const auto t = p_z.dot(p_z);
        const auto [a, da, dda] = series(t, 1);
        const auto [b, db, ddb] = series(t, 2);
        const auto s = skew(p_z), s2 = s.mm(s), eye = at::eye(3, p_z.options());
        const auto basis = at::stack({skew(eye[0]), skew(eye[1]), skew(eye[2])});
        const auto ds2 = basis.matmul(s) + s.matmul(basis);
        const auto z = p_z.view({3, 1, 1}), zz = p_z.outer(p_z);
        const auto first = 2 * da * z * s + a * basis + 2 * db * z * s2 + b * ds2;
        const auto second =
            (2 * da * eye + 4 * dda * zz).view({3, 3, 1, 1}) * s +
            2 * da * (z.unsqueeze(1) * basis.unsqueeze(0) + z.unsqueeze(0) * basis.unsqueeze(1)) +
            (2 * db * eye + 4 * ddb * zz).view({3, 3, 1, 1}) * s2 +
            2 * db * (z.unsqueeze(1) * ds2.unsqueeze(0) + z.unsqueeze(0) * ds2.unsqueeze(1)) +
            b * (basis.unsqueeze(1).matmul(basis.unsqueeze(0)) +
                 basis.unsqueeze(0).matmul(basis.unsqueeze(1)));
        return {eye + a * s + b * s2, first.permute({1, 2, 0}), second.permute({2, 3, 0, 1})};
    }

    std::tuple<Tensor, Tensor, Tensor> rotation_derivatives(const Tensor &p_z)
    {
        return Rotation::matrix_derivatives(p_z);
    }

    /// Applies a scalar-first quaternion to Cartesian row vectors.
    Tensor rotate_vectors(const Tensor &p_quaternion, const Tensor &p_vectors)
    {
        TORCH_CHECK_VALUE(p_vectors.dim() && p_vectors.size(-1) == 3, "vector must have a final dimension of length 3.");
        return p_vectors.to(p_quaternion).matmul(as_matrix(p_quaternion).t());
    }

    /// Returns the quaternion conjugate used for an inverse active rotation.
    Tensor inverse_quaternion(const Tensor &p_quaternion)
    {
        return at::cat({p_quaternion.slice(0, 0, 1), -p_quaternion.slice(0, 1)});
    }

    /// Places part coordinates using the same exponential-map rotation as the numerical assembly.
    Tensor placed_nodes(const Tensor &p_nodes, const std::optional<Tensor> &p_rotation,
                        const std::optional<Tensor> &p_translation)
    {
        auto nodes = p_nodes.view({-1, 3});
        if (p_rotation)
            nodes = nodes.matmul(rotation(p_rotation->to(nodes)).t());
        return p_translation ? nodes + p_translation->to(nodes) : nodes;
    }

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("rotate_vectors", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(rotate_vectors)));
        m.def("inverse_quaternion", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(inverse_quaternion)));
        m.def("placed_nodes", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(placed_nodes)));
        m.def("skew_symmetric", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(skew)));
        m.def("normalize_quaternion",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(normalized)));
        m.def("quaternion_from_rotvec",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(from_rotvec)));
        m.def("quaternion_from_matrix",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(from_matrix)));
        m.def("quaternion_from_euler",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(from_euler)));
        m.def("quaternion_as_matrix",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(as_matrix)));
        m.def("quaternion_as_euler",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(as_euler)));
        m.def("quaternion_as_rotvec",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(as_rotvec)));
        m.def("quaternion_product",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(product)));
        m.def("rotation_derivatives",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(rotation_derivatives)));
    }
} // namespace torchfea
