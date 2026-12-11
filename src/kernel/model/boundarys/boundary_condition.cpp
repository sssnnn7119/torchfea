#include "model/boundarys/boundary_condition.h"

#include "model/assembler.h"

namespace torchfea
{
    void BoundaryCondition::update(const Assembler &p_assembler)
    {
        const auto &def = this->get_definition();
        const auto &instance = p_assembler.get_instance(def.m_instance);
        const auto &set = p_assembler.get_part(instance.get_definition().m_part_name)
                              .get_definition()
                              .m_node_sets.at(def.m_set);
        const auto [start, end] = p_assembler.get_rgc_slice(def.m_instance);
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid boundary node set.");
        }
        for (const auto component : def.m_components)
        {
            TORCH_CHECK(component >= 0 && component < 3, "Invalid boundary component.");
        }
        const auto nodes =
            torch::tensor(set, torch::TensorOptions().dtype(torch::kLong).device(p_assembler.get_device()));
        this->_get_runtime().m_indices =
            (start + 3 * nodes.unsqueeze(1) + torch::tensor(def.m_components, nodes.options())).flatten();
    }
    std::unique_ptr<BaseBoundary> BoundaryConditionDefinition::build() const
    {
        return std::make_unique<BoundaryCondition>(*this);
    }
}  // namespace torchfea
