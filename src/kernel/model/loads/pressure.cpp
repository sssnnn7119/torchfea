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
    torch::Tensor Pressure::pressure() const
    {
        return this->m_parameters[0];
    }
    void Pressure::pressure(const double p_value)
    {
        this->m_parameters = torch::tensor({p_value}, torch::kDouble).flatten();
    }
    void Pressure::initialize(Assembly &p_assembly)
    {
        this->ContinuousLoad::initialize(p_assembly);
        this->m_load_index = this->assembly()->get_instance(this->m_instance_name)->m_RGC_index;
        const auto index_offset = this->assembly()->m_RGC_list_indexStart.at(this->m_load_index);
        this->m_surface_element =
            p_assembly.get_instance(this->m_instance_name)->surfaces().get_elements(this->m_surface_set);
        std::vector<torch::Tensor> _Vdot_indices;
        std::vector<torch::Tensor> _Vdot_2_indices;

        for (size_t surf_ind = 0; surf_ind < this->m_surface_element.size(); ++surf_ind)
        {
            const auto &surf_elem = this->m_surface_element[surf_ind];
            if (surf_elem->m_elems.size(0) == 0)
            {
                continue;
            }

            const auto Vdot_indices =
                torch::stack({surf_elem->m_elems * 3, surf_elem->m_elems * 3 + 1, surf_elem->m_elems * 3 + 2},
                             1)
                    .to(torch::kLong);
            auto Vdot_2_indices =
                torch::stack({surf_elem->m_elems
                                  .reshape({surf_elem->m_elems.size(0), 1, surf_elem->m_elems.size(1), 1, 1})
                                  .repeat({1, 3, 1, 3, surf_elem->m_elems.size(1)})
                                  .flatten(),
                              torch::arange(3, surf_elem->m_elems.device())
                                  .reshape({1, 3, 1, 1, 1})
                                  .repeat({surf_elem->m_elems.size(0), 1, surf_elem->m_elems.size(1), 3,
                                           surf_elem->m_elems.size(1)})
                                  .flatten(),
                              surf_elem->m_elems
                                  .reshape({surf_elem->m_elems.size(0), 1, 1, 1, surf_elem->m_elems.size(1)})
                                  .repeat({1, 3, surf_elem->m_elems.size(1), 3, 1})
                                  .flatten(),
                              torch::arange(3, surf_elem->m_elems.device())
                                  .reshape({1, 1, 1, 3, 1})
                                  .repeat({surf_elem->m_elems.size(0), 3, surf_elem->m_elems.size(1), 1,
                                           surf_elem->m_elems.size(1)})
                                  .flatten()},
                             0)
                    .to(torch::kLong);
            Vdot_2_indices =
                torch::stack(
                    {Vdot_2_indices[0] * 3 + Vdot_2_indices[1], Vdot_2_indices[2] * 3 + Vdot_2_indices[3]}, 0)
                    .to(torch::kLong);
            _Vdot_indices.push_back(Vdot_indices);
            _Vdot_2_indices.push_back(Vdot_2_indices);
        }
        this->m_Vdot_indices = torch::cat(_Vdot_indices, 0) + index_offset;
        this->m_Vdot_2_indices = torch::cat(_Vdot_2_indices, 1) + index_offset;
    }
    std::vector<torch::Tensor> Pressure::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                        const bool p_if_onlyforce) const
    {
        const auto node_pos =
            this->assembly()->get_instance(this->m_instance_name)->nodes() + p_RGC.at(this->m_load_index);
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
            return {this->m_Vdot_indices.flatten(), -this->pressure() * Vdot_values.flatten()};
        }
        return {this->m_Vdot_indices.flatten(), -this->pressure() * Vdot_values.flatten(),
                this->m_Vdot_2_indices, -this->pressure() * Vdot_2_values.flatten()};
    }
    torch::Tensor Pressure::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto node_pos =
            this->assembly()->get_instance(this->m_instance_name)->nodes() + p_RGC.at(this->m_load_index);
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
        return -this->pressure() * V;
    }
    std::vector<torch::Tensor> &Pressure::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        for (size_t surf_ind = 0; surf_ind < this->m_surface_element.size(); ++surf_ind)
        {
            p_RGC_remain_index.at(this->m_load_index)
                .index_put_(
                    {std::get<0>(torch::_unique(this->m_surface_element[surf_ind]->m_elems.flatten())).cpu()},
                    true);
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
