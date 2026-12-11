#pragma once

#include "assembly/boundarys/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Prescribed translation or rotation components of a reference point.
    struct BoundaryConditionRpDefinition final : BoundaryDefinition
    {
        /// Selects reference-point components fixed at zero.
        ///
        /// @param[in] p_rp Reference point name.
        /// @param[in] p_components Components in [0,6), translations followed by rotations.
        BoundaryConditionRpDefinition(std::string p_rp, std::vector<int64_t> p_components)
            : m_rp(std::move(p_rp)), m_components(std::move(p_components))
        {
        }
        std::string m_rp;                   ///< Registered reference point.
        std::vector<int64_t> m_components;  ///< Selected local components.
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return New independently owned component with unresolved runtime references.
        std::unique_ptr<BaseBoundary> build() const override;
    };

    /// Eliminates selected reference point degrees of freedom.
    class BoundaryConditionRp final
        : public TypedComponent<BoundaryConditionRpDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Provides the full-coordinate indices prescribed by this component.
        ///
        /// @return Flattened full-coordinate indices of dependent or fixed components, int64.
        const torch::Tensor &get_output_dofs() const override
        {
            return this->_get_runtime().m_indices;
        }

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;
    };
}  // namespace torchfea
