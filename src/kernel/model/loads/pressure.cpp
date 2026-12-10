#include "model/loads/pressure.h"

#include "model/assembly.h"
#include "detail/tensor_graph.h"

namespace torchfea
{
    using torch::indexing::Slice;

    Pressure::Pressure(std::string p_instance_name, std::string p_surface_set, const double p_pressure)
    {
        this->m_surface_set = std::move(p_surface_set);
        this->m_instance_name = std::move(p_instance_name);
        this->m_parameters = torch::tensor({p_pressure}, torch::kDouble).flatten();
    }
    torch::Tensor Pressure::get_pressure() const
    {
        return this->m_parameters[0];
    }
    void Pressure::set_pressure(const double p_value)
    {
        this->m_parameters = torch::tensor({p_value}, torch::kDouble).flatten();
    }
    void Pressure::initialize(Assembly &p_assembly)
    {
        this->ContinuousLoad::initialize(p_assembly);
        this->m_load_index = this->get_assembly()->get_instance(this->m_instance_name)->m_RGC_index;
        const auto index_offset = this->get_assembly()->m_RGC_list_indexStart.at(this->m_load_index);
        this->m_surface_element =
            p_assembly.get_instance(this->m_instance_name)->get_surfaces().get_elements(this->m_surface_set);
        std::vector<torch::Tensor> _Vdot_indices;
        for (const auto &surf_elem : this->m_surface_element)
        {
            if (surf_elem->m_elems.size(0) == 0)
            {
                continue;
            }
            const auto nodes = surf_elem->m_elems.to(torch::kLong);
            const auto components = torch::arange(3, nodes.options()).view({1, 3, 1});
            _Vdot_indices.push_back(nodes.unsqueeze(1) * 3 + components + index_offset);
        }
        this->m_Vdot_indices = _Vdot_indices.size() == 1 ? _Vdot_indices.front() : torch::cat(_Vdot_indices);
        const auto dofs = this->m_Vdot_indices.flatten(1);
        auto pairs = torch::empty({2, dofs.size(0), dofs.size(1), dofs.size(1)}, dofs.options());
        pairs[0].copy_(dofs.unsqueeze(2));
        pairs[1].copy_(dofs.unsqueeze(1));
        this->m_Vdot_2_indices = pairs.view({2, -1});
    }
    std::vector<torch::Tensor> Pressure::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                        const bool p_if_onlyforce) const
    {
        const auto node_pos =
            this->get_assembly()->get_instance(this->m_instance_name)->get_nodes() + p_RGC.at(this->m_load_index);
        torch::Tensor Vdot_values;
        torch::Tensor Vdot_2_values;

        for (size_t surf_ind = 0; surf_ind < this->m_surface_element.size(); ++surf_ind)
        {
            const auto &surf_elem = this->m_surface_element[surf_ind];
            if (surf_elem->m_elems.size(0) == 0)
            {
                continue;
            }

            const auto shape_fun_added = torch::cat({surf_elem->m_shape_function_gaussian[0].unsqueeze(1),
                                                     surf_elem->m_shape_function_gaussian[1]},
                                                    1);
            auto r_added_gaussian =
                torch::zeros({surf_elem->m_num_gaussian, surf_elem->m_elems.size(0), 3, 3}, node_pos.options());
            for (int64_t a = 0; a < surf_elem->m_num_nodes_per_elem; ++a)
            {
                r_added_gaussian +=
                    torch::einsum("gm, ei->geim", {shape_fun_added.index({Slice(), Slice(), a}),
                                                   node_pos.index({surf_elem->m_elems.index({Slice(), a})})});
            }

            const auto det_ra = r_added_gaussian.det();
            const auto inv_ra = r_added_gaussian.inverse();
            const auto det_radra = torch::einsum("ge, gemi->geim", {det_ra, inv_ra});
            const auto Vdra =
                (1. / 3) * torch::einsum("g, geim->geim", {surf_elem->m_gaussian_weight, det_radra});
            Vdot_values = torch::einsum("gma, geim->eia", {shape_fun_added, Vdra});
            if (p_if_onlyforce)
            {
                continue;
            }
            const auto part_I = torch::einsum("geim, genj->geimjn", {det_radra, inv_ra});
            const auto part_II = part_I.permute({0, 1, 2, 5, 4, 3});
            const auto Vdra_2 = (1. / 3) * torch::einsum("g, geimjn->geimjn",
                                                         {surf_elem->m_gaussian_weight, part_I - part_II});
            Vdot_2_values =
                torch::einsum("gma, gnb, geimjn->eiajb", {shape_fun_added, shape_fun_added, Vdra_2});
        }
        if (p_if_onlyforce)
        {
            return {this->m_Vdot_indices.flatten(), -this->get_pressure() * Vdot_values.flatten()};
        }
        return {this->m_Vdot_indices.flatten(), -this->get_pressure() * Vdot_values.flatten(),
                this->m_Vdot_2_indices, -this->get_pressure() * Vdot_2_values.flatten()};
    }
    torch::Tensor Pressure::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto node_pos =
            this->get_assembly()->get_instance(this->m_instance_name)->get_nodes() + p_RGC.at(this->m_load_index);
        auto V = torch::scalar_tensor(0, node_pos.options());
        for (size_t surf_ind = 0; surf_ind < this->m_surface_element.size(); ++surf_ind)
        {
            const auto &surf_elem = this->m_surface_element[surf_ind];
            if (surf_elem->m_elems.size(0) == 0)
            {
                continue;
            }

            const auto shape_fun_added = torch::cat({surf_elem->m_shape_function_gaussian[0].unsqueeze(1),
                                                     surf_elem->m_shape_function_gaussian[1]},
                                                    1);
            auto r_added_gaussian =
                torch::zeros({surf_elem->m_num_gaussian, surf_elem->m_elems.size(0), 3, 3}, node_pos.options());
            for (int64_t a = 0; a < surf_elem->m_num_nodes_per_elem; ++a)
            {
                r_added_gaussian +=
                    torch::einsum("gm, ei->geim", {shape_fun_added.index({Slice(), Slice(), a}),
                                                   node_pos.index({surf_elem->m_elems.index({Slice(), a})})});
            }

            const auto V_now = surf_elem->m_gaussian_weight.view({-1, 1}) * r_added_gaussian.det();
            V += V_now.sum() / 3.;
        }
        return -this->get_pressure() * V;
    }
    std::vector<torch::Tensor> &Pressure::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        auto &mask = p_RGC_remain_index.at(this->m_load_index);
        for (const auto &surf_elem : this->m_surface_element)
        {
            mask.index_fill_(0, surf_elem->m_elems.flatten().to(mask.device(), torch::kLong), true);
        }
        return p_RGC_remain_index;
    }
    void Pressure::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->ContinuousLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_surface_element);
        p_graph.detach(this->m_Vdot_indices);
        p_graph.detach(this->m_Vdot_2_indices);
    }

} // namespace torchfea
