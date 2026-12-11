#pragma once

#include "assembly/boundarys/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Zero prescribed displacements on selected local components of a node set.
    struct BoundaryConditionDefinition final : BoundaryDefinition
    {
        /// Selects node-set displacement components fixed at zero.
        ///
        /// @param[in] p_instance Name of target instance.
        /// @param[in] p_set Name of local node set.
        /// @param[in] p_components Cartesian components to eliminate.
        BoundaryConditionDefinition(std::string p_instance, std::string p_set,
                                    std::vector<int64_t> p_components)
            : m_instance(std::move(p_instance)), m_set(std::move(p_set)),
              m_components(std::move(p_components))
        {
        }

        /// Constructs the CPU model for this assembly definition.
        ///
        /// @param[in] p_parameters Input parameters for the concrete model.
        /// @return Model owned by the assembly across device preparations.
        std::unique_ptr<BaseBoundary> create_component(const ComponentParameters &p_parameters) const override;
        std::string m_instance;             ///< Target instance.
        std::string m_set;                  ///< Target node set.
        std::vector<int64_t> m_components;  ///< Zero-based Cartesian component numbers.
    };

    /// Node-set boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryCondition final
        : public TypedAssemblyComponent<BoundaryConditionDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
    {
    public:
        using TypedAssemblyComponent::TypedAssemblyComponent;
    };
}  // namespace torchfea
