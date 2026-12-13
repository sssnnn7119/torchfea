#include "assembly/boundarys/boundary_condition_rp.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{

    void BoundaryConditionRpDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
        p_out.indices(this->m_components);
    }

    std::shared_ptr<const BoundaryDefinition> BoundaryConditionRpDefinition::deserialize(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        const auto components = p_in.indices();
        return std::make_shared<BoundaryConditionRpDefinition>(rp_name, components);
    }

    std::shared_ptr<BaseBoundary> BoundaryConditionRpDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BoundaryConditionRpDefinition>(*this);
        }
        return std::shared_ptr<BoundaryConditionRp>(new BoundaryConditionRp(std::move(definition)));
    }

    void BoundaryConditionRpRuntime::build_dofs()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_boundary_def;
        const auto &rp = assembly->get_reference_point(def.m_rp_name);
        for (const auto dof : def.m_components)
        {
            TORCH_CHECK(dof >= 0 && static_cast<uint64_t>(dof) < rp.get_num_rgc_dofs(), "Invalid reference component.");
        }
        this->m_output_dofs = torch::tensor(def.m_components, torch::kLong) + rp.get_rgc_slice().first;
    }

    void BoundaryConditionRp::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected BoundaryConditionRpParameters.");
        this->m_parameters = parameters->clone();
    }

    BoundaryConditionRpRuntime &BoundaryConditionRp::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const BoundaryConditionRpRuntime &BoundaryConditionRp::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const BoundaryConditionRpRuntime> BoundaryConditionRp::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
}  // namespace torchfea
