#include "assembly/boundarys/boundary_condition.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{

    void BoundaryConditionDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_node_set_name);
        p_out.indices(this->m_components);
    }

    std::shared_ptr<const BoundaryDefinition> BoundaryConditionDefinition::deserialize(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto node_set_name = p_in.text();
        const auto components = p_in.indices();
        return std::make_shared<BoundaryConditionDefinition>(instance_name, node_set_name, components);
    }

    std::shared_ptr<BaseBoundary> BoundaryConditionDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BoundaryConditionDefinition>(*this);
        }
        return std::shared_ptr<BoundaryCondition>(new BoundaryCondition(std::move(definition)));
    }

    void BoundaryConditionRuntime::build_dofs()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_boundary_def;
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto part = instance.get_part_runtime();
        const auto &set = part->m_node_sets.at(def.m_node_set_name);
        const auto [start, end] = instance.get_rgc_slice();
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid boundary node set.");
        }
        for (const auto component : def.m_components)
        {
            TORCH_CHECK(component >= 0 && component < 3, "Invalid boundary component.");
        }
        const auto nodes = torch::tensor(set, torch::kLong);
        this->m_output_dofs =
            (start + 3 * nodes.unsqueeze(1) + torch::tensor(def.m_components, nodes.options())).flatten();
    }

    void BoundaryCondition::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected BoundaryConditionParameters.");
        this->m_parameters = parameters->clone();
    }

    BoundaryConditionRuntime &BoundaryCondition::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const BoundaryConditionRuntime &BoundaryCondition::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const BoundaryConditionRuntime> BoundaryCondition::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
