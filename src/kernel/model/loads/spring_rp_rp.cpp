#include "model/loads/spring_rp_rp.h"

#include "model/assembly.h"
#include "detail/tensor_graph.h"
#include "model/loads/spring.h"

namespace torchfea
{
    using torch::indexing::Slice;
    SpringRpRp::SpringRpRp(std::string p_rp_name1, std::string p_rp_name2, const double p_k,
                               const std::optional<double> p_rest_length)
    {
        this->m_rp_name1 = std::move(p_rp_name1);
        this->m_rp_name2 = std::move(p_rp_name2);
        const auto rl = p_rest_length.value_or(-1.0);
        this->m_parameters = torch::tensor({p_k, rl}, torch::kDouble);
    }
    torch::Tensor SpringRpRp::get_k() const
    {
        return this->m_parameters[0];
    }
    void SpringRpRp::set_k(const double p_value)
    {
        this->set_k(torch::scalar_tensor(p_value, this->m_parameters.options()));
    }
    void SpringRpRp::set_k(const torch::Tensor &p_value)
    {
        this->m_parameters[0] = p_value;
    }
    torch::Tensor SpringRpRp::get_rest_length() const
    {
        return this->m_parameters[1];
    }
    void SpringRpRp::set_rest_length(const double p_value)
    {
        this->set_rest_length(torch::scalar_tensor(p_value, this->m_parameters.options()));
    }
    void SpringRpRp::set_rest_length(const torch::Tensor &p_value)
    {
        this->m_parameters[1] = p_value;
    }
    void SpringRpRp::initialize(Assembly &p_assembly)
    {
        this->BaseLoad::initialize(p_assembly);
        const auto rp1 = p_assembly.get_reference_point(this->m_rp_name1);
        const auto rp2 = p_assembly.get_reference_point(this->m_rp_name2);
        this->m_rp_index1 = rp1->m_RGC_index;
        this->m_rp_index2 = rp2->m_RGC_index;
        const auto s1 = p_assembly.m_RGC_list_indexStart.at(this->m_rp_index1);
        const auto s2 = p_assembly.m_RGC_list_indexStart.at(this->m_rp_index2);
        this->m_idx_tr1 =
            torch::arange(s1, s1 + 3, torch::TensorOptions().device(p_assembly.m_device).dtype(torch::kLong));
        this->m_idx_tr2 =
            torch::arange(s2, s2 + 3, torch::TensorOptions().device(p_assembly.m_device).dtype(torch::kLong));
        if (this->get_rest_length().item<double>() < 0)
        {
            const auto p1 = rp1->m_node.to(p_assembly.m_device).to(c10::get_default_dtype_as_scalartype());
            const auto p2 = rp2->m_node.to(p_assembly.m_device).to(c10::get_default_dtype_as_scalartype());
            this->set_rest_length(torch::linalg_norm(p2 - p1).item<double>());
        }
    }
    std::vector<torch::Tensor> SpringRpRp::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                            const bool p_if_onlyforce) const
    {
        const auto rp1 = this->get_assembly()->get_reference_point(this->m_rp_name1);
        const auto rp2 = this->get_assembly()->get_reference_point(this->m_rp_name2);
        const auto x1 =
            rp1->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
            p_RGC.at(this->m_rp_index1).slice(0, 0, 3);
        const auto x2 =
            rp2->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
            p_RGC.at(this->m_rp_index2).slice(0, 0, 3);

        const auto d = x2 - x1;
        const auto l = torch::linalg_norm(d);
        constexpr double eps = 1e-16;
        if (l.item<double>() < eps)
        {
            const auto F_indices = torch::cat({this->m_idx_tr1, this->m_idx_tr2}, 0);
            const auto F_values = torch::zeros({6}, x1.options());
            if (p_if_onlyforce)
            {
                return {F_indices, F_values};
            }
            const auto K_indices = torch::zeros({2, 0}, x1.options().dtype(torch::kLong));
            const auto K_values = torch::zeros({0}, x1.options());
            return {F_indices, F_values, K_indices, K_values};
        }
        const auto n = d / l;
        const auto f = this->get_k() * (l - this->get_rest_length()) * n;
        const auto f1 = f;
        const auto f2 = -f;
        const auto F_indices = torch::cat({this->m_idx_tr1, this->m_idx_tr2}, 0);
        const auto F_values = torch::cat({f1, f2}, 0);
        if (p_if_onlyforce)
        {
            return {F_indices, F_values};
        }
        const auto K_block = _spring_tangent_block(d, this->get_k(), this->get_rest_length());
        const auto rows11 = this->m_idx_tr1.repeat_interleave(3);
        const auto cols11 = this->m_idx_tr1.repeat({3});
        const auto rows12 = this->m_idx_tr1.repeat_interleave(3);
        const auto cols12 = this->m_idx_tr2.repeat({3});
        const auto rows21 = this->m_idx_tr2.repeat_interleave(3);
        const auto cols21 = this->m_idx_tr1.repeat({3});
        const auto rows22 = this->m_idx_tr2.repeat_interleave(3);
        const auto cols22 = this->m_idx_tr2.repeat({3});
        const auto K_indices = torch::stack({torch::cat({rows11, rows12, rows21, rows22}, 0),
                                             torch::cat({cols11, cols12, cols21, cols22}, 0)},
                                            0);
        const auto K_values = torch::cat({(-K_block).reshape({-1}), K_block.reshape({-1}),
                                          K_block.reshape({-1}), (-K_block).reshape({-1})},
                                         0);
        return {F_indices, F_values, K_indices, K_values};
    }
    torch::Tensor SpringRpRp::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto rp1 = this->get_assembly()->get_reference_point(this->m_rp_name1);
        const auto rp2 = this->get_assembly()->get_reference_point(this->m_rp_name2);
        const auto x1 =
            rp1->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
            p_RGC.at(this->m_rp_index1).slice(0, 0, 3);
        const auto x2 =
            rp2->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
            p_RGC.at(this->m_rp_index2).slice(0, 0, 3);
        const auto l = torch::linalg_norm(x2 - x1);
        return -0.5 * this->get_k() * (l - this->get_rest_length()).pow(2);
    }
    std::vector<torch::Tensor> &SpringRpRp::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(this->m_rp_index1).index_put_({Slice(0, 3)}, true);
        p_RGC_remain_index.at(this->m_rp_index2).index_put_({Slice(0, 3)}, true);
        return p_RGC_remain_index;
    }
    void SpringRpRp::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_idx_tr1);
        p_graph.detach(this->m_idx_tr2);
    }

} // namespace torchfea
