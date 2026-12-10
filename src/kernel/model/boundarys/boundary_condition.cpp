#include "model/assembler.h"
namespace torchfea
{
    void BoundaryCondition::update(const Assembler &p_assembler)
    {
        const auto &def = this->get_definition();
        const auto &instance = p_assembler.instance(def.m_instance);
        const auto &set = p_assembler.part(instance.get_definition().m_part_name)
                              .get_definition()
                              .m_node_sets.at(def.m_set);
        const auto [start, end] = p_assembler.rgc_slice(def.m_instance);
        TORCH_CHECK(set.scalar_type() == torch::kLong && set.dim() == 1 &&
                        ((set >= 0) & (set < (end - start) / 3)).all().item<bool>(),
                    "Invalid boundary node set.");
        for (const auto component : def.m_components)
            TORCH_CHECK(component >= 0 && component < 3, "Invalid boundary component.");
        const auto nodes = set.to(p_assembler.device());
        this->m_indices =
            (start + 3 * nodes.unsqueeze(1) + torch::tensor(def.m_components, nodes.options())).flatten();
    }
    std::unique_ptr<BaseBoundary> BoundaryConditionDefinition::build() const
    {
        return std::make_unique<BoundaryCondition>(*this);
    }
}  // namespace torchfea
