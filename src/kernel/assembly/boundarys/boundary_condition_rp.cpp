#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/assembly_runtime.h"

namespace torchfea
{
    std::unique_ptr<BaseBoundary> BoundaryConditionRpDefinition::build() const
    {
        return std::make_unique<BoundaryConditionRp>(*this);
    }
    void BoundaryConditionRp::update(const AssemblyRuntime &p_runtime)
    {
        const auto &def = this->get_definition();
        const auto &rp = p_runtime.get_reference_point(def.m_rp);
        for (const auto dof : def.m_components)
        {
            TORCH_CHECK(dof >= 0 && dof < rp.get_num_rgc_dofs(), "Invalid reference component.");
        }
        this->_get_runtime().m_indices =
            torch::tensor(def.m_components,
                          torch::TensorOptions().device(p_runtime.get_device()).dtype(torch::kLong)) +
            p_runtime.get_rgc_slice(def.m_rp).first;
    }
}  // namespace torchfea
