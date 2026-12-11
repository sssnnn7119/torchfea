#pragma once

#include "model/component.h"

#include <memory>

namespace torchfea
{
    class BaseBoundary;

    /// Resolved prescribed-coordinate indices of one boundary calculation component.
    struct BoundaryRuntime
    {
        torch::Tensor m_indices;  ///< Flattened full-coordinate indices [n], int64.
    };

    /// Prescribed-coordinate definition with a factory for the runtime prescription.
    struct BoundaryDefinition : ComponentDefinition
    {
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return New unbound boundary condition.
        virtual std::unique_ptr<BaseBoundary> build() const = 0;
    };

    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public Component
    {
    public:
        /// Provides the full-coordinate indices prescribed by this component.
        ///
        /// @return Global indices of prescribed components.
        virtual const torch::Tensor &get_output_dofs() const = 0;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;
    };
}  // namespace torchfea
