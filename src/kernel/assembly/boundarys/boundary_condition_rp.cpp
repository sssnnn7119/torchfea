#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/assembly.h"

namespace torchfea
{
    std::unique_ptr<BoundaryRuntime>
    BoundaryConditionRpDefinition::build(const ComponentParameters &p_parameters,
                                         const AssemblyRuntime &p_runtime) const
    {
        BoundaryConditionRp component(*this);
        component.set_parameters(p_parameters);
        component.update(p_runtime);
        return std::make_unique<BoundaryRuntime>(std::move(component.get_runtime()));
    }
    void BoundaryConditionRp::update(const AssemblyRuntime &p_runtime)
    {
        this->get_runtime().update(this->get_definition(), p_runtime);
    }
    void BoundaryRuntime::update(const BoundaryConditionRpDefinition &p_definition,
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
    }
}  // namespace torchfea
