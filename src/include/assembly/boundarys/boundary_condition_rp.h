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
        /// Constructs the CPU model for this assembly definition.
        ///
        /// @param[in] p_parameters Input parameters for the concrete model.
        /// @return Model owned by the assembly across device preparations.
        std::unique_ptr<BaseBoundary> create_component(const ComponentParameters &p_parameters) const override;
    };

    /// Reference-point boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryConditionRp final
        : public TypedAssemblyComponent<BoundaryConditionRpDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
    {
    public:
        using TypedAssemblyComponent::TypedAssemblyComponent;
    };
}  // namespace torchfea
