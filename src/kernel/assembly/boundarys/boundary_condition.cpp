#include "assembly/boundarys/boundary_condition.h"

#include "assembly/assembly.h"

namespace torchfea
{
    BoundaryRuntime::BoundaryRuntime(const BoundaryConditionDefinition &p_definition, const EmptyParameters &,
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
        this->m_device = this->m_indices.device();
    }
    std::unique_ptr<BoundaryRuntime>
    BoundaryConditionDefinition::build(const ComponentParameters &p_parameters,
                                       const AssemblyRuntime &p_runtime) const
    {
        const auto *parameters = dynamic_cast<const EmptyParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Unexpected component parameter type.");
        return std::make_unique<BoundaryRuntime>(*this, *parameters, p_runtime);
    }
}  // namespace torchfea
