#include "assembly/boundarys/boundary_condition.h"

#include "assembly/assembly.h"

namespace torchfea
{

    std::shared_ptr<BaseBoundary> BoundaryConditionDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BoundaryConditionDefinition>(*this);
        }
        return std::shared_ptr<BoundaryCondition>(new BoundaryCondition(std::move(definition)));
    }

    BoundaryConditionRuntime::BoundaryConditionRuntime(const BoundaryConditionDefinition &p_definition, const BoundaryConditionParameters &,
                                 const AssemblyRuntime &p_runtime)
    {
        const auto &def = p_definition;
        const auto &instance = p_runtime.get_instance(def.m_instance);
        const auto &set = instance.get_part_runtime()->m_node_sets.at(def.m_set);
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

    BoundaryConditionRuntime &BoundaryCondition::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const BoundaryConditionRuntime &BoundaryCondition::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const BoundaryConditionRuntime> BoundaryCondition::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void BoundaryCondition::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected BoundaryConditionParameters.");
        this->set_parameters(*parameters);
    }
}  // namespace torchfea
