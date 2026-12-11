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
        /// Prepares standalone prescribed-coordinate calculations from model inputs.
        ///
        /// @param[in] p_parameters EmptyParameters required by the zero-displacement boundary.
        /// @param[in] p_runtime Assembly providing coordinate ranges and topology selection.
        /// @return Owned runtime containing resolved prescribed coordinates.
        std::unique_ptr<BoundaryRuntime> build(const ComponentParameters &p_parameters,
                                               const AssemblyRuntime &p_runtime) const override;
    };

    /// Reference-point boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryConditionRp final
        : public TypedComponent<BoundaryConditionRpDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;
    };
}  // namespace torchfea
