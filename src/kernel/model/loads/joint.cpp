#include "model/loads/joint.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "utils/rotation.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace torchfea
{
    namespace
    {
        using namespace at::indexing;

        /// Evaluates the Taylor series and two derivatives for a quaternion coefficient.
        /// @param[in] p_t Squared rotation-vector norm.
        /// @param[in] p_offset Zero for cosine or one for sine divided by the angle.
        /// @return Coefficient and its first and second derivatives with respect to t.
        std::array<Tensor, 3> _series(const Tensor &p_t, int p_offset)
        {
            std::array<double, 24> coefficients{};
            for (size_t n = 0; n < coefficients.size(); ++n)
                coefficients[n] = (n % 2 ? -1. : 1.) * std::pow(0.25, n) /
                                  std::tgamma(2 * n + p_offset + 1) * (p_offset ? 0.5 : 1.);
            const auto coeff = at::tensor(coefficients, at::kDouble).to(p_t);
            const auto n = at::arange(24, p_t.options());
            const auto powers = at::cat({at::ones({1}, p_t.options()), p_t.reshape({1}), at::pow(p_t, n.slice(0, 2))});
            return {coeff.dot(powers), (coeff * n).slice(0, 1).dot(powers.narrow(0, 0, 23)),
                    (coeff * n * (n - 1)).slice(0, 2).dot(powers.narrow(0, 0, 22))};
        }

        /// Multiplies scalar-first quaternions with broadcasting over the leading axes.
        /// @param[in] p_q1 Left quaternion.
        /// @param[in] p_q2 Right quaternion.
        /// @return Quaternion product.
        Tensor _quaternion_product(const Tensor &p_q1, const Tensor &p_q2)
        {
            const auto a = p_q1.slice(-1, 1);
            const auto b = p_q2.slice(-1, 1);
            const auto w1 = p_q1.select(-1, 0).unsqueeze(-1);
            const auto w2 = p_q2.select(-1, 0).unsqueeze(-1);
            const auto ax = a.select(-1, 0), ay = a.select(-1, 1), az = a.select(-1, 2);
            const auto bx = b.select(-1, 0), by = b.select(-1, 1), bz = b.select(-1, 2);
            const auto cross = at::stack({ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx}, -1);
            return at::cat({w1 * w2 - (a * b).sum(-1, true), w1 * b + w2 * a + cross}, -1);
        }

        /// Differentiates the exponential-map unit quaternion.
        /// @param[in] p_z Three rotation-vector components.
        /// @return Quaternion, Jacobian and Hessian.
        std::tuple<Tensor, Tensor, Tensor> _quaternion_derivatives(const Tensor &p_z)
        {
            const auto t = p_z.dot(p_z);
            const auto [w, w_t, w_tt] = _series(t, 0);
            const auto [c, c_t, c_tt] = _series(t, 1);
            const auto eye = at::eye(3, p_z.options());
            const auto value = at::cat({w.reshape({1}), c * p_z});
            const auto first = at::cat({(2 * w_t * p_z).unsqueeze(0), c * eye + 2 * c_t * p_z.outer(p_z)});
            const auto second = at::cat({
                (2 * w_t * eye + 4 * w_tt * p_z.outer(p_z)).unsqueeze(0),
                2 * c_t * (at::einsum("ai,j->aij", {eye, p_z}) + at::einsum("aj,i->aij", {eye, p_z}) +
                           at::einsum("ij,a->aij", {eye, p_z})) + 4 * c_tt * at::einsum("a,i,j->aij", {p_z, p_z, p_z})});
            return {value, first, second};
        }

        /// Differentiates the relative unit quaternion with respect to both endpoint states.
        /// @param[in] p_z1 First endpoint's rotation vector.
        /// @param[in] p_z2 Second endpoint's rotation vector.
        /// @return Principal quaternion, its four-by-twelve Jacobian and its Hessian.
        std::tuple<Tensor, Tensor, Tensor> _relative_quaternion_derivatives(const Tensor &p_z1, const Tensor &p_z2)
        {
            const auto [q1, dq1, ddq1] = _quaternion_derivatives(p_z1);
            const auto [q2, dq2, ddq2] = _quaternion_derivatives(p_z2);
            const auto conjugate = at::tensor({1., -1., -1., -1.}, p_z1.options());
            const auto left = conjugate * q1;
            const auto dleft = conjugate.unsqueeze(1) * dq1;
            const auto ddleft = conjugate.view({4, 1, 1}) * ddq1;
            const auto value = _quaternion_product(left, q2);
            auto first = at::zeros({4, 12}, p_z1.options());
            auto second = at::zeros({4, 12, 12}, p_z1.options());
            first.slice(1, 3, 6).copy_(_quaternion_product(dleft.t(), q2).t());
            first.slice(1, 9, 12).copy_(_quaternion_product(left, dq2.t()).t());
            second.index({Slice(), Slice(3, 6), Slice(3, 6)}).copy_(
                _quaternion_product(ddleft.permute({1, 2, 0}), q2).permute({2, 0, 1}));
            second.index({Slice(), Slice(9, 12), Slice(9, 12)}).copy_(
                _quaternion_product(left, ddq2.permute({1, 2, 0})).permute({2, 0, 1}));
            const auto cross = _quaternion_product(dleft.t().unsqueeze(1), dq2.t().unsqueeze(0)).permute({2, 0, 1});
            second.index({Slice(), Slice(3, 6), Slice(9, 12)}).copy_(cross);
            second.index({Slice(), Slice(9, 12), Slice(3, 6)}).copy_(cross.transpose(1, 2));
            const double sign = value[0].item<double>() < 0. ? -1. : 1.;
            return {sign * value, sign * first, sign * second};
        }

        /// Differentiates the principal rotation-vector logarithm.
        /// @param[in] p_q Unit quaternion with nonnegative scalar component.
        /// @return Rotation vector, Jacobian and Hessian with respect to q.
        std::tuple<Tensor, Tensor, Tensor> _quaternion_log_derivatives(const Tensor &p_q)
        {
            const auto w = p_q[0];
            const auto v = p_q.slice(0, 1);
            const auto s2 = v.dot(v);
            const auto eye = at::eye(3, p_q.options());
            Tensor phi, phi_w, phi_ww, phi_v, phi_vv, phi_wv;
            if (s2.item<double>() < 1e-10)
            {
                phi = 2 / w - 2 * s2 / (3 * w.pow(3)) + 2 * s2.square() / (5 * w.pow(5));
                phi_w = -2 / w.square() + 2 * s2 / w.pow(4) - 2 * s2.square() / w.pow(6);
                phi_ww = 4 / w.pow(3) - 8 * s2 / w.pow(5) + 12 * s2.square() / w.pow(7);
                const auto phi_t = -2 / (3 * w.pow(3)) + 4 * s2 / (5 * w.pow(5));
                phi_v = 2 * phi_t * v;
                phi_vv = 2 * phi_t * eye + 16 / (5 * w.pow(5)) * v.outer(v);
                phi_wv = 2 * (2 / w.pow(4) - 4 * s2 / w.pow(6)) * v;
            }
            else
            {
                const auto s = s2.sqrt();
                const auto denominator = s2 + w.square();
                const auto angle = 2 * at::atan2(s, w);
                const auto angle_s = 2 * w / denominator;
                phi = angle / s;
                const auto phi_s = angle_s / s - angle / s2;
                const auto phi_ss = -4 * w / denominator.square() - 2 * angle_s / s2 +
                                    2 * angle / s.pow(3);
                phi_w = -2 / denominator;
                phi_ww = 4 * w / denominator.square();
                phi_v = phi_s * v / s;
                phi_vv = (phi_s / s) * eye + (phi_ss / s2 - phi_s / s.pow(3)) * v.outer(v);
                phi_wv = 4 * v / denominator.square();
            }
            const auto value = phi * v;
            const auto first = at::cat({(phi_w * v).unsqueeze(1), phi * eye + v.outer(phi_v)}, 1);
            const auto wv = phi_w * eye + v.outer(phi_wv);
            const auto vv = at::einsum("ai,j->aij", {eye, phi_v}) + at::einsum("aj,i->aij", {eye, phi_v}) +
                            at::einsum("a,ij->aij", {v, phi_vv});
            const auto second = at::cat({at::cat({(phi_ww * v).view({3, 1, 1}), wv.unsqueeze(1)}, 2),
                                         at::cat({wv.unsqueeze(2), vv}, 2)}, 1);
            return {value, first, second};
        }
    } // namespace

    _PenaltyJoint::_PenaltyJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters)
        : BaseLoad(std::move(p_parameters)), m_reference(p_reference_index), m_second_reference(p_second_reference_index)
    {
        TORCH_CHECK_VALUE(this->m_reference != this->m_second_reference, "A joint needs two different reference points.");
        TORCH_CHECK_VALUE(this->m_parameters.numel() >= 4 && this->m_parameters.isfinite().all().item<bool>() &&
                              this->m_parameters[0].item<double>() > 0.,
                          "Joint stiffness must be positive and the anchor must be finite.");
    }

    void _PenaltyJoint::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(this->m_reference >= 0 && static_cast<size_t>(this->m_reference) < p_reference_count &&
                              this->m_second_reference >= 0 && static_cast<size_t>(this->m_second_reference) < p_reference_count,
                          "Unknown joint reference point");
    }

    void _PenaltyJoint::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto start = 3 * static_cast<int64_t>(p_part.m_nodes.size());
        std::fill_n(p_active.begin() + start + 6LL * this->m_reference, 6, true);
        std::fill_n(p_active.begin() + start + 6LL * this->m_second_reference, 6, true);
    }

    void _PenaltyJoint::initialize(const Assembly &p_assembly)
    {
        const auto points = p_assembly.reference_points();
        const auto &reference = p_assembly.reference_nodes();
        this->m_node1 = points[this->m_reference].m_node.to(reference);
        this->m_node2 = points[this->m_second_reference].m_node.to(reference);
        this->m_rp_index1 = p_assembly.reference_point_RGC_index(this->m_reference);
        this->m_rp_index2 = p_assembly.reference_point_RGC_index(this->m_second_reference);
        const auto start1 = p_assembly.index_start(this->m_rp_index1);
        const auto start2 = p_assembly.index_start(this->m_rp_index2);
        const auto indices_options = reference.options().dtype(at::kLong);
        this->m_indices_force = at::cat({at::arange(start1, start1 + 6, indices_options),
                                  at::arange(start2, start2 + 6, indices_options)});
    }

    Serializable::Fields _PenaltyJoint::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("reference_index", this->m_reference);
        fields.emplace("second_reference_index", this->m_second_reference);
        return fields;
    }

    Tensor _PenaltyJoint::_coordinates(at::TensorList p_RGC) const
    {
        return at::cat({p_RGC.at(this->m_rp_index1), p_RGC.at(this->m_rp_index2)});
    }

    Tensor _PenaltyJoint::_relative_motion(const Tensor &p_q1, const Tensor &p_q2) const
    {
        const auto point = this->m_parameters.narrow(0, 1, 3);
        const auto rotation1 = Rotation::from_rotvec(p_q1.slice(0, 3));
        const auto rotation2 = Rotation::from_rotvec(p_q2.slice(0, 3));
        const auto r1 = rotation1.as_matrix();
        const auto r2 = rotation2.as_matrix();
        const auto x1 = this->m_node1 + p_q1.narrow(0, 0, 3) + r1.mv(point - this->m_node1);
        const auto x2 = this->m_node2 + p_q2.narrow(0, 0, 3) + r2.mv(point - this->m_node2);
        return at::cat({r1.t().mv(x2 - x1), rotation1.inverse().compose(rotation2).as_rotvec()});
    }

    std::tuple<Tensor, Tensor, Tensor> _PenaltyJoint::_motion_derivatives(const Tensor &p_coordinates) const
    {
        const auto q = p_coordinates.view({2, 6});
        const auto [r1, dr1, ddr1] = Rotation::matrix_derivatives(q[0].slice(0, 3));
        const auto [r2, dr2, ddr2] = Rotation::matrix_derivatives(q[1].slice(0, 3));
        const auto rotations = at::stack({r1, r2});
        const auto drotations = at::stack({dr1, dr2});
        const auto ddrotations = at::stack({ddr1, ddr2});
        const auto point = this->m_parameters.narrow(0, 1, 3);
        const auto nodes = at::stack({this->m_node1, this->m_node2});
        const auto eye = at::eye(3, p_coordinates.options());
        const auto arm = point - nodes;
        const auto x = nodes + q.narrow(1, 0, 3) + at::einsum("nab,nb->na", {rotations, arm});
        const auto local_dx = at::cat({eye.expand({2, 3, 3}),
                                       at::einsum("nabi,nb->nai", {drotations, arm})}, -1);
        const auto dx = at::block_diag({local_dx[0], local_dx[1]}).reshape({2, 3, 12});
        const auto local_ddx = at::einsum("nabij,nb->naij", {ddrotations, arm});
        auto ddx = p_coordinates.new_zeros({2, 3, 12, 12});
        ddx.index({0, Slice(), Slice(3, 6), Slice(3, 6)}).copy_(local_ddx[0]);
        ddx.index({1, Slice(), Slice(9, 12), Slice(9, 12)}).copy_(local_ddx[1]);
        const auto delta = x[1] - x[0];
        const auto ddelta = dx[1] - dx[0];
        const auto dddelta = ddx[1] - ddx[0];
        const auto a = r1.t();
        auto da = p_coordinates.new_zeros({3, 3, 12});
        auto dda = p_coordinates.new_zeros({3, 3, 12, 12});
        da.slice(2, 3, 6).copy_(dr1.transpose(0, 1));
        dda.index({Slice(), Slice(), Slice(3, 6), Slice(3, 6)}).copy_(ddr1.transpose(0, 1));
        const auto translation = a.mv(delta);
        const auto dtranslation = at::einsum("abi,b->ai", {da, delta}) + a.mm(ddelta);
        const auto ddtranslation = at::einsum("abij,b->aij", {dda, delta}) +
                                   at::einsum("abi,bj->aij", {da, ddelta}) +
                                   at::einsum("abj,bi->aij", {da, ddelta}) +
                                   at::einsum("ab,bij->aij", {a, dddelta});
        const auto [quaternion, dq, ddq] = _relative_quaternion_derivatives(q[0].slice(0, 3), q[1].slice(0, 3));
        const auto [rotation, dr_dq, ddr_dq] = _quaternion_log_derivatives(quaternion);
        const auto drotation = dr_dq.mm(dq);
        const auto ddrotation = at::einsum("ab,bij->aij", {dr_dq, ddq}) +
                                at::einsum("abc,bi,cj->aij", {ddr_dq, dq, dq});
        return {at::cat({translation, rotation}), at::cat({dtranslation, drotation}),
                at::cat({ddtranslation, ddrotation})};
    }

    Tensor _PenaltyJoint::_energy(const Tensor &p_coordinates) const
    {
        const auto motion = this->_relative_motion(p_coordinates.narrow(0, 0, 6), p_coordinates.narrow(0, 6, 6));
        const auto constrained = this->_constrained_motion(motion);
        return 0.5 * this->m_parameters[0] * constrained.dot(constrained);
    }

    std::vector<Tensor> _PenaltyJoint::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto [motion, jacobian, hessian] = this->_motion_derivatives(this->_coordinates(p_RGC));
        const auto [constrained, J, H] = this->_constrain_derivatives(motion, jacobian, hessian);
        const auto k = this->m_parameters[0];
        const auto force = -k * J.t().mv(constrained);
        if (p_if_onlyforce)
            return {this->m_indices_force, force};
        const auto tangent = -k * (J.t().mm(J) + at::einsum("a,aij->ij", {constrained, H}));
        const auto tangent_values = tangent.flatten();
        const auto nonzero = tangent_values.ne(0);
        const auto K_indices = at::stack({this->m_indices_force.repeat_interleave(12).index({nonzero}),
                                          this->m_indices_force.repeat({12}).index({nonzero})});
        return {this->m_indices_force, force, K_indices, tangent_values.index({nonzero})};
    }

    Tensor _PenaltyJoint::_get_potential_energy(at::TensorList p_RGC) const
    {
        return -this->_energy(this->_coordinates(p_RGC));
    }

    SingleDoFJoint::SingleDoFJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters)
        : _PenaltyJoint(p_reference_index, p_second_reference_index, std::move(p_parameters))
    {
        TORCH_CHECK_VALUE(this->m_parameters.numel() == 10 && this->m_parameters.slice(0, 4).norm().item<double>() > 0.,
                          "free_direction must be a nonzero finite six-vector.");
    }

    Tensor SingleDoFJoint::_constrained_motion(const Tensor &p_motion) const
    {
        const auto direction = this->m_parameters.slice(0, 4);
        return p_motion - direction * (p_motion.dot(direction) / direction.dot(direction));
    }

    std::tuple<Tensor, Tensor, Tensor> SingleDoFJoint::_constrain_derivatives(
        const Tensor &p_motion, const Tensor &p_jacobian, const Tensor &p_hessian) const
    {
        const auto direction = this->m_parameters.slice(0, 4);
        const auto projector = at::eye(6, p_motion.options()) - direction.outer(direction) / direction.dot(direction);
        return {projector.mv(p_motion), projector.mm(p_jacobian), at::einsum("ab,bij->aij", {projector, p_hessian})};
    }

    SphericalJoint::SphericalJoint(int p_reference_index, int p_second_reference_index, Tensor p_parameters)
        : _PenaltyJoint(p_reference_index, p_second_reference_index, std::move(p_parameters))
    {
    }

    Tensor SphericalJoint::_constrained_motion(const Tensor &p_motion) const
    {
        return p_motion.narrow(0, 0, 3);
    }

    std::tuple<Tensor, Tensor, Tensor> SphericalJoint::_constrain_derivatives(
        const Tensor &p_motion, const Tensor &p_jacobian, const Tensor &p_hessian) const
    {
        return {p_motion.narrow(0, 0, 3), p_jacobian.narrow(0, 0, 3), p_hessian.narrow(0, 0, 3)};
    }
} // namespace torchfea
