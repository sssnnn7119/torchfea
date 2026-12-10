#pragma once
#include "model/component.h"
namespace torchfea
{
    class BaseBoundary;
    /// Prescribed-coordinate definition with a factory for the runtime prescription.
    struct BoundaryDefinition : ComponentDefinition
    {
        /// @return New unbound boundary condition.
        virtual std::unique_ptr<BaseBoundary> build() const = 0;
    };
    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public Component
    {
    public:
        /// @return Global indices of prescribed components.
        virtual const torch::Tensor &get_output_dofs() const = 0;
        void set_required_DoFs(torch::Tensor &p_mask) const override;
    };
}  // namespace torchfea
