#include "model/loads/spring_rp_point.h"

#include "model/assembly.h"
#include "detail/tensor_graph.h"
#include "model/loads/spring.h"

namespace torchfea
{
    using torch::indexing::Slice;
    SpringRpPoint::SpringRpPoint(std::string p_rp_name, const std::vector<double> &p_point,
                                     const double p_k, const std::optional<double> p_rest_length)
    {
        this->m_rp_name = std::move(p_rp_name);
        this->m_point = torch::tensor(p_point, c10::get_default_dtype_as_scalartype());
        this->m_k = torch::tensor(p_k, c10::get_default_dtype_as_scalartype());
        this->m_rest_length = p_rest_length
                                  ? torch::tensor(*p_rest_length, c10::get_default_dtype_as_scalartype())
                                  : torch::Tensor{};
    }
    void SpringRpPoint::initialize(Assembly &p_assembly)
    {
        this->BaseLoad::initialize(p_assembly);
        const auto rp = p_assembly.get_reference_point(this->m_rp_name);
        this->m_rp_index = rp->m_RGC_index;
        const auto s = p_assembly.m_RGC_list_indexStart.at(this->m_rp_index);
        this->m_idx_tr =
            torch::arange(s, s + 3, torch::TensorOptions().device(p_assembly.m_device).dtype(torch::kLong));
        this->m_point = this->m_point.detach().clone();
        if (!this->m_rest_length.defined())
        {
            const auto x0 = rp->m_node.to(p_assembly.m_device).to(c10::get_default_dtype_as_scalartype());
            this->m_rest_length = torch::linalg_norm(this->m_point - x0);
        }
    }
    std::vector<torch::Tensor> SpringRpPoint::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                               const bool p_if_onlyforce) const
    {
        const auto rp = this->get_assembly()->get_reference_point(this->m_rp_name);
        const auto x = rp->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
                       p_RGC.at(this->m_rp_index).slice(0, 0, 3);

        const auto d = this->m_point - x;
        const auto l = torch::linalg_norm(d);
        constexpr double eps = 1e-16;
        if (l.item<double>() < eps)
        {
            const auto F_indices = this->m_idx_tr;
            const auto F_values = torch::zeros({3}, x.options());
            if (p_if_onlyforce)
            {
                return {F_indices, F_values};
            }
            const auto K_indices = torch::zeros({2, 0}, x.options().dtype(torch::kLong));
            const auto K_values = torch::zeros({0}, x.options());
            return {F_indices, F_values, K_indices, K_values};
        }
        const auto n = d / l;
        const auto f = this->m_k * (l - this->m_rest_length) * n;
        const auto F_indices = this->m_idx_tr;
        const auto F_values = f;
        if (p_if_onlyforce)
        {
            return {F_indices, F_values};
        }
        const auto K_block = _spring_tangent_block(d, this->m_k, this->m_rest_length);
        const auto rows = this->m_idx_tr.repeat_interleave(3);
        const auto cols = this->m_idx_tr.repeat({3});
        const auto K_indices = torch::stack({rows, cols}, 0);
        const auto K_values = (-K_block).reshape({-1});
        return {F_indices, F_values, K_indices, K_values};
    }
    torch::Tensor SpringRpPoint::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto rp = this->get_assembly()->get_reference_point(this->m_rp_name);
        const auto x = rp->m_node.to(this->get_assembly()->m_device).to(c10::get_default_dtype_as_scalartype()) +
                       p_RGC.at(this->m_rp_index).slice(0, 0, 3);
        const auto l = torch::linalg_norm(this->m_point - x);
        return -0.5 * this->m_k * (l - this->m_rest_length).pow(2);
    }
    std::vector<torch::Tensor> &SpringRpPoint::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(this->m_rp_index).index_put_({Slice(0, 3)}, true);
        return p_RGC_remain_index;
    }
    void SpringRpPoint::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->BaseLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_idx_tr);
        p_graph.detach(this->m_point);
        p_graph.detach(this->m_k);
        p_graph.detach(this->m_rest_length);
    }

} // namespace torchfea
