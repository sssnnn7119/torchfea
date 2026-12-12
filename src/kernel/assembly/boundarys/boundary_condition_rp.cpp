#include "assembly/boundarys/boundary_condition_rp.h"

#include "assembly/assembly.h"

namespace torchfea
{

    std::shared_ptr<BaseBoundary> BoundaryConditionRpDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BoundaryConditionRpDefinition>(*this);
        }
        return std::shared_ptr<BoundaryConditionRp>(new BoundaryConditionRp(std::move(definition)));
    }

    BoundaryConditionRpRuntime::BoundaryConditionRpRuntime(const BoundaryConditionRpDefinition &p_definition, const BoundaryConditionRpParameters &,
                                 const AssemblyRuntime &p_runtime)
    {
        const auto &def = p_definition;
        const auto &rp = p_runtime.get_reference_point(def.m_rp);
        for (const auto dof : def.m_components)
        {
            TORCH_CHECK(dof >= 0 && dof < rp.get_num_rgc_dofs(), "Invalid reference component.");
        }
        this->m_indices =
            torch::tensor(def.m_components,
                          torch::TensorOptions().device(p_runtime.get_device()).dtype(torch::kLong)) +
            p_runtime.get_rgc_slice(def.m_rp).first;
        this->m_device = this->m_indices.device();
    }

    BoundaryConditionRpRuntime &BoundaryConditionRp::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const BoundaryConditionRpRuntime &BoundaryConditionRp::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const BoundaryConditionRpRuntime> BoundaryConditionRp::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void BoundaryConditionRp::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected BoundaryConditionRpParameters.");
        this->set_parameters(*parameters);
    }
}  // namespace torchfea
