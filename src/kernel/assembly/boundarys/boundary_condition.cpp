#include "assembly/boundarys/boundary_condition.h"

#include "assembly/assembly.h"

namespace torchfea
{
    void BoundaryCondition::update(const AssemblyRuntime &p_runtime)
    {
        this->get_runtime().update(this->get_definition(), p_runtime);
    }
    void BoundaryRuntime::update(const BoundaryConditionDefinition &p_definition,
                                 const AssemblyRuntime &p_runtime)
    {
        const auto &def = p_definition;
        const auto &instance = p_runtime.get_instance(def.m_instance);
        const auto &set = instance.get_part().get_definition().m_node_sets.at(def.m_set);
        const auto [start, end] = p_runtime.get_rgc_slice(def.m_instance);
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid boundary node set.");
        }
        for (const auto component : def.m_components)
        {
            TORCH_CHECK(component >= 0 && component < 3, "Invalid boundary component.");
        }
        const auto nodes =
            torch::tensor(set, torch::TensorOptions().dtype(torch::kLong).device(p_runtime.get_device()));
        this->m_indices =
            (start + 3 * nodes.unsqueeze(1) + torch::tensor(def.m_components, nodes.options())).flatten();
    }
    std::unique_ptr<BoundaryRuntime>
    BoundaryConditionDefinition::build(const ComponentParameters &p_parameters,
                                       const AssemblyRuntime &p_runtime) const
    {
        BoundaryCondition component(*this);
        component.set_parameters(p_parameters);
        component.update(p_runtime);
        return std::make_unique<BoundaryRuntime>(std::move(component.get_runtime()));
    }
}  // namespace torchfea
