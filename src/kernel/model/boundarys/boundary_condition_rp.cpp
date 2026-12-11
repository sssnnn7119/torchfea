#include "model/boundarys/boundary_condition_rp.h"
#include "model/assembler.h"

namespace torchfea
{
    std::unique_ptr<BaseBoundary> BoundaryConditionRpDefinition::build() const
    {
        return std::make_unique<BoundaryConditionRp>(*this);
    }
    void BoundaryConditionRp::update(const Assembler &p_assembler)
    {
        const auto &def = this->get_definition();
        const auto &rp = p_assembler.get_reference_point(def.m_rp);
        for (const auto dof : def.m_components)
        {
            TORCH_CHECK(dof >= 0 && dof < rp.get_num_rgc_dofs(), "Invalid reference component.");
        }
        this->_get_runtime().m_indices =
            torch::tensor(def.m_components,
                          torch::TensorOptions().device(p_assembler.get_device()).dtype(torch::kLong)) +
            p_assembler.get_rgc_slice(def.m_rp).first;
    }
}  // namespace torchfea
