#include "model/loads/penalty_joint.h"

#include "detail/tensor_graph.h"
#include "model/assembly.h"
#include "utils/rotation.h"

#include <array>
#include <cmath>

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;
    namespace
    {
        /// Returns the cosine or sine-over-angle coefficients at half the rotation angle.
        constexpr std::array<double, 24> half_angle_coefficients(const int p_offset)
        {
            std::array<double, 24> coefficients{};
            for (int n = 0; n < 24; ++n)
            {
                long double factorial = 1;
                for (int i = 2; i <= 2 * n + p_offset; ++i)
                {
                    factorial *= i;
                }
                coefficients[n] = (n % 2 == 0 ? 1. : -1.) /
                                  static_cast<double>((uint64_t{1} << (2 * n + p_offset)) * factorial);
            }
            return coefficients;
        }
        constexpr auto COS_HALF = half_angle_coefficients(0);
        constexpr auto SIN_HALF_OVER_ANGLE = half_angle_coefficients(1);

        /// Differentiates a unit quaternion twice with respect to its rotation vector.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _quaternion_derivatives(
            const torch::Tensor &p_z)
        {
            const auto t = p_z.matmul(p_z);
            const auto [w, w_t, w_tt] = _series(t, COS_HALF);
            const auto [c, c_t, c_tt] = _series(t, SIN_HALF_OVER_ANGLE);
            const auto eye = torch::eye(3, p_z.options());
            const auto value = torch::cat({w.reshape({1}), c * p_z});
            const auto first =
                torch::cat({(2 * w_t * p_z).index({None}), c * eye + 2 * c_t * torch::outer(p_z, p_z)});
            const auto second = torch::cat(
                {(2 * w_t * eye + 4 * w_tt * torch::outer(p_z, p_z)).index({None}),
                 2 * c_t *
                         (torch::einsum("ai,j->aij", {eye, p_z}) + torch::einsum("aj,i->aij", {eye, p_z}) +
                          torch::einsum("ij,a->aij", {eye, p_z})) +
                     4 * c_tt * torch::einsum("a,i,j->aij", {p_z, p_z, p_z})});
            return {value, first, second};
        }

        /// Differentiates the principal relative quaternion in both reference point coordinates.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _relative_quaternion_derivatives(
            const torch::Tensor &p_z1, const torch::Tensor &p_z2)
        {
            auto [q1, dq1, ddq1] = _quaternion_derivatives(p_z1);
            const auto [q2, dq2, ddq2] = _quaternion_derivatives(p_z2);
            const auto conjugate = torch::tensor({1.0, -1.0, -1.0, -1.0}, p_z1.options());
            std::tie(q1, dq1, ddq1) = std::make_tuple(conjugate * q1, conjugate.index({Slice(), None}) * dq1,
                                                      conjugate.index({Slice(), None, None}) * ddq1);
            const auto value = _quaternion_product(q1, q2);
            auto first = torch::zeros({4, 12}, p_z1.options());
            auto second = torch::zeros({4, 12, 12}, p_z1.options());
            first.index_put_({Slice(), Slice(3, 6)}, _quaternion_product(dq1.t(), q2).t());
            first.index_put_({Slice(), Slice(9, 12)}, _quaternion_product(q1, dq2.t()).t());
            second.index_put_({Slice(), Slice(3, 6), Slice(3, 6)},
                              _quaternion_product(ddq1.permute({1, 2, 0}), q2).permute({2, 0, 1}));
            second.index_put_({Slice(), Slice(9, 12), Slice(9, 12)},
                              _quaternion_product(q1, ddq2.permute({1, 2, 0})).permute({2, 0, 1}));
            const auto cross =
                _quaternion_product(dq1.t().index({Slice(), None}), dq2.t().index({None, Slice()}))
                    .permute({2, 0, 1});
            second.index_put_({Slice(), Slice(3, 6), Slice(9, 12)}, cross);
            second.index_put_({Slice(), Slice(9, 12), Slice(3, 6)}, cross.transpose(1, 2));
            const auto sign = (value[0] < 0).item<bool>() ? -1.0 : 1.0;
            return {sign * value, sign * first, sign * second};
        }

        /// Differentiates the principal rotation vector with respect to quaternion components.
        std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> _quaternion_log_derivatives(
            const torch::Tensor &p_q)
        {
            const auto w = p_q[0];
            const auto v = p_q.index({Slice(1, None)});
            const auto s2 = v.matmul(v);
            const auto eye = torch::eye(3, p_q.options());
            torch::Tensor phi, phi_w, phi_ww, phi_v, phi_vv, phi_wv;
            if ((s2 < 1e-10).item<bool>())
            {
                phi = 2 / w - 2 * s2 / (3 * w.pow(3)) + 2 * s2.pow(2) / (5 * w.pow(5));
                phi_w = -2 / w.pow(2) + 2 * s2 / w.pow(4) - 2 * s2.pow(2) / w.pow(6);
                phi_ww = 4 / w.pow(3) - 8 * s2 / w.pow(5) + 12 * s2.pow(2) / w.pow(7);
                const auto phi_t = -2 / (3 * w.pow(3)) + 4 * s2 / (5 * w.pow(5));
                const auto phi_tt = 4 / (5 * w.pow(5));
                const auto phi_wt = 2 / w.pow(4) - 4 * s2 / w.pow(6);
                phi_v = 2 * phi_t * v;
                phi_vv = 2 * phi_t * eye + 4 * phi_tt * torch::outer(v, v);
                phi_wv = 2 * phi_wt * v;
            }
            else
            {
                const auto s = torch::sqrt(s2);
                const auto denominator = s2 + w * w;
                const auto angle = 2 * torch::atan2(s, w);
                const auto angle_s = 2 * w / denominator;
                const auto angle_w = -2 * s / denominator;
                phi = angle / s;
                const auto phi_s = angle_s / s - angle / s.pow(2);
                const auto phi_ss =
                    -4 * w / denominator.pow(2) - 2 * angle_s / s.pow(2) + 2 * angle / s.pow(3);
                phi_w = angle_w / s;
                phi_ww = 4 * w / denominator.pow(2);
                const auto phi_sw = 2 * (s2 - w * w) / (denominator.pow(2) * s) - angle_w / s.pow(2);
                phi_v = phi_s * v / s;
                phi_vv = phi_s / s * eye + (phi_ss / s2 - phi_s / s.pow(3)) * torch::outer(v, v);
                phi_wv = phi_sw * v / s;
            }
            const auto value = phi * v;
            auto first = torch::zeros({3, 4}, p_q.options());
            auto second = torch::zeros({3, 4, 4}, p_q.options());
            first.index_put_({Slice(), 0}, phi_w * v);
            first.index_put_({Slice(), Slice(1, None)}, phi * eye + torch::outer(v, phi_v));
            second.index_put_({Slice(), 0, 0}, phi_ww * v);
            second.index_put_({Slice(), 0, Slice(1, None)}, phi_w * eye + torch::outer(v, phi_wv));
            second.index_put_({Slice(), Slice(1, None), 0}, second.index({Slice(), 0, Slice(1, None)}));
            second.index_put_({Slice(), Slice(1, None), Slice(1, None)},
                              torch::einsum("ai,j->aij", {eye, phi_v}) +
                                  torch::einsum("aj,i->aij", {eye, phi_v}) +
                                  torch::einsum("a,ij->aij", {v, phi_vv}));
            return {value, first, second};
        }
    } // namespace

    PenaltyJoint::PenaltyJoint(std::string p_rp_name1, std::string p_rp_name2,
                               const torch::Tensor &p_connection_point, const double p_k)
    {
        if (p_rp_name1 == p_rp_name2)
        {
            throw std::invalid_argument("A joint needs two different reference points.");
        }
        const auto point = p_connection_point.to(torch::kDouble);
        if (point.sizes() != at::IntArrayRef{3} || !point.isfinite().all().item<bool>())
        {
            throw std::invalid_argument("connection_point must contain three finite global coordinates.");
        }
        if (!std::isfinite(p_k) || p_k <= 0)
        {
            throw std::invalid_argument("k must be finite and positive.");
        }
        this->m_rp_name1 = std::move(p_rp_name1);
        this->m_rp_name2 = std::move(p_rp_name2);
        this->m_parameters = torch::cat({torch::tensor({p_k}, point.options()), point.clone()});
    }
    torch::Tensor PenaltyJoint::get_k() const
    {
        return this->m_parameters[0];
    }
    void PenaltyJoint::set_k(const double p_value)
    {
        if (!std::isfinite(p_value) || p_value <= 0)
        {
            throw std::invalid_argument("k must be finite and positive.");
        }
        this->m_parameters[0] = p_value;
    }
    torch::Tensor PenaltyJoint::get_connection_point() const
    {
        return this->m_parameters.slice(0, 1, 4);
    }
    void PenaltyJoint::set_connection_point(const torch::Tensor &p_value)
    {
        const auto point = p_value.to(this->m_parameters.options());
        if (point.sizes() != at::IntArrayRef{3} || !point.isfinite().all().item<bool>())
        {
            throw std::invalid_argument("connection_point must contain three finite global coordinates.");
        }
        this->m_parameters.slice(0, 1, 4).copy_(point);
    }
    void PenaltyJoint::initialize(Assembly &p_assembly)
    {
        this->BaseLoad::initialize(p_assembly);
        const auto rp1 = p_assembly.get_reference_point(this->m_rp_name1);
        const auto rp2 = p_assembly.get_reference_point(this->m_rp_name2);
        this->m_rp_index1 = rp1->m_RGC_index;
        this->m_rp_index2 = rp2->m_RGC_index;
        this->m_node1 = rp1->m_node;
        this->m_node2 = rp2->m_node;
        const std::array starts = {p_assembly.m_RGC_list_indexStart.at(this->m_rp_index1),
                                   p_assembly.m_RGC_list_indexStart.at(this->m_rp_index2)};
        std::vector<torch::Tensor> indices;
        for (const auto start : starts)
        {
            indices.push_back(torch::arange(
                start, start + 6, torch::TensorOptions().device(p_assembly.m_device).dtype(torch::kLong)));
        }
        this->m_indices_force = torch::cat(indices);
    }
    torch::Tensor PenaltyJoint::_relative_motion(const torch::Tensor &p_q1, const torch::Tensor &p_q2) const
    {
        const auto point = this->get_connection_point().to(p_q1.options());
        const auto node1 = this->m_node1.to(p_q1.options());
        const auto node2 = this->m_node2.to(p_q1.options());
        const auto rotation1 = Rotation::from_rotvec(p_q1.index({Slice(3, None)}));
        const auto rotation2 = Rotation::from_rotvec(p_q2.index({Slice(3, None)}));
        const auto r1 = rotation1.as_matrix();
        const auto r2 = rotation2.as_matrix();
        const auto x1 = node1 + p_q1.index({Slice(None, 3)}) + r1.matmul(point - node1);
        const auto x2 = node2 + p_q2.index({Slice(None, 3)}) + r2.matmul(point - node2);
        const auto translation = r1.t().matmul(x2 - x1);
        const auto rotation = rotation1.inverse().compose(rotation2).as_rotvec();
        return torch::cat({translation, rotation});
    }
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PenaltyJoint::_motion_derivatives(
        const torch::Tensor &p_coordinates) const
    {
        const auto q1 = p_coordinates.index({Slice(None, 6)});
        const auto q2 = p_coordinates.index({Slice(6, None)});
        const auto q = p_coordinates.reshape({2, 6});
        const auto point = this->get_connection_point().to(p_coordinates.options());
        const auto nodes = torch::stack({this->m_node1, this->m_node2}).to(p_coordinates.options());
        // Apply matrix_derivatives to both reference points in the Python vmap order.
        const auto [r1, dr1, ddr1] = Rotation::matrix_derivatives(q[0].slice(0, 3));
        const auto [r2, dr2, ddr2] = Rotation::matrix_derivatives(q[1].slice(0, 3));
        const auto rotations = torch::stack({r1, r2});
        const auto drotations = torch::stack({dr1, dr2});
        const auto ddrotations = torch::stack({ddr1, ddr2});
        const auto eye = torch::eye(3, p_coordinates.options());
        const auto arm = point - nodes;
        const auto x =
            nodes + q.index({Slice(), Slice(None, 3)}) + torch::einsum("nab,nb->na", {rotations, arm});
        const auto local_dx =
            torch::cat({eye.expand({2, -1, -1}), torch::einsum("nabi,nb->nai", {drotations, arm})}, -1);
        const auto dx = torch::block_diag({local_dx[0], local_dx[1]}).reshape({2, 3, 12});
        auto ddx = torch::zeros({2, 3, 12, 12}, p_coordinates.options());
        const auto local_ddx = torch::einsum("nabij,nb->naij", {ddrotations, arm});
        ddx.index_put_({0, Slice(), Slice(3, 6), Slice(3, 6)}, local_ddx[0]);
        ddx.index_put_({1, Slice(), Slice(9, 12), Slice(9, 12)}, local_ddx[1]);
        const auto delta = x[1] - x[0];
        const auto ddelta = dx[1] - dx[0];
        const auto dddelta = ddx[1] - ddx[0];
        const auto a = rotations[0].t();
        auto da = torch::zeros({3, 3, 12}, p_coordinates.options());
        auto dda = torch::zeros({3, 3, 12, 12}, p_coordinates.options());
        da.index_put_({Slice(), Slice(), Slice(3, 6)}, drotations[0].transpose(0, 1));
        dda.index_put_({Slice(), Slice(), Slice(3, 6), Slice(3, 6)}, ddrotations[0].transpose(0, 1));
        const auto translation = a.matmul(delta);
        const auto dtranslation = torch::einsum("abi,b->ai", {da, delta}) + a.matmul(ddelta);
        const auto ddtranslation =
            torch::einsum("abij,b->aij", {dda, delta}) + torch::einsum("abi,bj->aij", {da, ddelta}) +
            torch::einsum("abj,bi->aij", {da, ddelta}) + torch::einsum("ab,bij->aij", {a, dddelta});
        const auto [quaternion, dq, ddq] =
            _relative_quaternion_derivatives(q1.index({Slice(3, None)}), q2.index({Slice(3, None)}));
        const auto [rotation, dr_dq, ddr_dq] = _quaternion_log_derivatives(quaternion);
        const auto drotation = dr_dq.matmul(dq);
        const auto ddrotation =
            torch::einsum("ab,bij->aij", {dr_dq, ddq}) + torch::einsum("abc,bi,cj->aij", {ddr_dq, dq, dq});
        return {torch::cat({translation, rotation}), torch::cat({dtranslation, drotation}),
                torch::cat({ddtranslation, ddrotation})};
    }
    torch::Tensor PenaltyJoint::_energy(const torch::Tensor &p_coordinates) const
    {
        const auto motion = this->_relative_motion(p_coordinates.index({Slice(None, 6)}),
                                                   p_coordinates.index({Slice(6, None)}));
        const auto constrained = this->_constrained_motion(motion);
        const auto k = this->get_k().to(p_coordinates.options());
        return 0.5 * k * constrained.matmul(constrained);
    }
    torch::Tensor PenaltyJoint::_constrained_motion(const torch::Tensor &p_motion) const
    {
        throw std::logic_error("_constrained_motion method not implemented");
    }

    torch::Tensor PenaltyJoint::_coordinates(const std::vector<torch::Tensor> &p_RGC) const
    {
        return torch::cat(
            {p_RGC.at(this->m_rp_index1).reshape({-1}), p_RGC.at(this->m_rp_index2).reshape({-1})});
    }
    std::vector<torch::Tensor> PenaltyJoint::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                            const bool p_if_onlyforce) const
    {
        const auto coordinates = this->_coordinates(p_RGC);
        auto [motion, jacobian, motion_hessian] = this->_motion_derivatives(coordinates);
        torch::Tensor constrained;
        std::tie(constrained, jacobian, motion_hessian) =
            this->_constrain_derivatives(motion, jacobian, motion_hessian);
        const auto k = this->get_k().to(coordinates.options());
        const auto force = -k * jacobian.t().matmul(constrained);
        if (p_if_onlyforce)
        {
            return {this->m_indices_force, force};
        }
        const auto tangent =
            -k * (jacobian.t().matmul(jacobian) + torch::einsum("a,aij->ij", {constrained, motion_hessian}));
        const auto indices = this->m_indices_force;
        const auto tangent_values = tangent.reshape({-1});
        const auto nonzero = (tangent_values != 0);
        const auto stiffness_indices = torch::stack(
            {indices.repeat_interleave(12).index({nonzero}), indices.repeat({12}).index({nonzero})});
        return {indices, force, stiffness_indices, tangent_values.index({nonzero})};
    }
    torch::Tensor PenaltyJoint::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        return -this->_energy(this->_coordinates(p_RGC));
    }

    std::vector<torch::Tensor> &PenaltyJoint::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(this->m_rp_index1).fill_(true);
        p_RGC_remain_index.at(this->m_rp_index2).fill_(true);
        return p_RGC_remain_index;
    }
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PenaltyJoint::_constrain_derivatives(
        const torch::Tensor &p_motion, const torch::Tensor &p_jacobian, const torch::Tensor &p_hessian) const
    {
        throw std::logic_error("_constrain_derivatives method not implemented");
    }

    void PenaltyJoint::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_node1);
        p_graph.detach(this->m_node2);
    }
} // namespace torchfea
