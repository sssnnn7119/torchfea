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

        /// Prepares standalone prescribed-coordinate calculations from model inputs.
        ///
        /// @param[in] p_parameters EmptyParameters required by the zero-displacement boundary.
        /// @param[in] p_runtime Assembly providing coordinate ranges and topology selection.
        /// @return Owned runtime containing resolved prescribed coordinates.
        std::unique_ptr<BoundaryRuntime> build(const ComponentParameters &p_parameters,
                                               const AssemblyRuntime &p_runtime) const override;
        std::string m_instance;             ///< Target instance.
        std::string m_set;                  ///< Target node set.
        std::vector<int64_t> m_components;  ///< Zero-based Cartesian component numbers.
    };

    /// Node-set boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryCondition final
        : public TypedComponent<BoundaryConditionDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;
    };
}  // namespace torchfea
