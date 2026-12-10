#include "model/loads/body_force.h"

#include "detail/tensor_graph.h"
#include "model/elements/dimension3/element_3d.h"

#include "model/assembly.h"
#include "utils/rotation.h"

namespace torchfea
{
    using torch::indexing::None;
    using torch::indexing::Slice;

    BodyForce::BodyForce(std::string p_instance_name, std::string p_element_name,
                         const std::vector<double> &p_force_density)
    {
        this->m_parameters = torch::tensor(p_force_density, torch::kDouble);
        this->m_element_name = std::move(p_element_name);
        this->m_instance_name = std::move(p_instance_name);
    }
    void BodyForce::initialize(Assembly &p_assembly)
    {
        this->ContinuousLoad::initialize(p_assembly);
        this->m_element = std::dynamic_pointer_cast<Element3D>(
            p_assembly.get_instance(this->m_instance_name)->get_elements().at(this->m_element_name));
        TORCH_CHECK(this->m_element);
        const auto instance = p_assembly.get_instance(this->m_instance_name);
        this->m_pdU_indices = torch::stack({this->m_element->m_elems * 3, this->m_element->m_elems * 3 + 1,
                                            this->m_element->m_elems * 3 + 2},
                                           -1)
                                  .to(instance->get_nodes().device())
                                  .to(torch::kLong) +
                              instance->m_index_start;
        this->m_pdU_values =
            torch::einsum("i, ge, gea->eai", {this->get_force_density(), this->m_element->m_gaussian_weight,
                                              this->m_element->m_shape_function_d0_gaussian})
                .flatten();
        this->m_instance_RGC_index = instance->m_RGC_index;
    }
    torch::Tensor BodyForce::get_force_density() const
    {
        return this->m_parameters;
    }
    void BodyForce::set_force_density(const torch::Tensor &p_value)
    {
        this->m_parameters = p_value.to(torch::kDouble);
    }
    std::vector<torch::Tensor> BodyForce::_get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                         bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
        {
            return {this->m_pdU_indices.flatten(), this->m_pdU_values};
        }
        return {this->m_pdU_indices.flatten(), this->m_pdU_values,
                torch::zeros({2, 0},
                             torch::TensorOptions().device(this->m_pdU_values.device()).dtype(torch::kLong)),
                torch::zeros({0}, this->m_pdU_values.device())};
    }
    torch::Tensor BodyForce::_get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const
    {
        const auto U = p_RGC.at(this->m_instance_RGC_index) +
                       this->get_assembly()->get_instance(this->m_instance_name)->get_nodes();
        const auto &elems = this->m_element;
        auto displacement_gaussian =
            torch::zeros({elems->m_cls.m_num_gaussian, elems->m_elems.size(0), 3}, U.device());
        for (int64_t i = 0; i < elems->m_cls.m_num_nodes_per_elem; ++i)
        {
            displacement_gaussian =
                displacement_gaussian +
                torch::einsum("ge, ei->gei",
                              {elems->m_shape_function_d0_gaussian.index({Slice(), Slice(), i}),
                               U.index({elems->m_elems.index({Slice(), i})})});
        }
        const auto potential_energy = torch::einsum(
            "gei, i, ge->", {displacement_gaussian, this->get_force_density(), elems->m_gaussian_weight});
        return potential_energy;
    }
    std::vector<torch::Tensor> &BodyForce::set_required_DoFs(
        std::vector<torch::Tensor> &p_RGC_remain_index) const
    {
        p_RGC_remain_index.at(0).index_put_({this->m_element->m_elems.flatten().cpu()}, true);
        return p_RGC_remain_index;
    }
    void BodyForce::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->ContinuousLoad::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_pdU_indices);
        p_graph.detach(this->m_pdU_values);
        p_graph.detach(this->m_element);
    }
} // namespace torchfea
