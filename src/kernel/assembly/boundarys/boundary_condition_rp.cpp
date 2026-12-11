#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/assembly.h"

namespace torchfea
{
    std::unique_ptr<BoundaryRuntime>
    BoundaryConditionRpDefinition::build(const ComponentParameters &p_parameters,
                                         const AssemblyRuntime &p_runtime) const
    {
        const auto *parameters = dynamic_cast<const EmptyParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Unexpected component parameter type.");
        return std::make_unique<BoundaryRuntime>(*this, *parameters, p_runtime);
    }
    BoundaryRuntime::BoundaryRuntime(const BoundaryConditionRpDefinition &p_definition, const EmptyParameters &,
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
}  // namespace torchfea
