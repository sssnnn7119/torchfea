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

        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return New independently owned component with unresolved runtime references.
        std::unique_ptr<BaseBoundary> build() const override;
        std::string m_instance;             ///< Target instance.
        std::string m_set;                  ///< Target node set.
        std::vector<int64_t> m_components;  ///< Zero-based Cartesian component numbers.
    };

    /// Eliminates prescribed components from the independent coordinate vector.
    class BoundaryCondition final
        : public TypedComponent<BoundaryConditionDefinition, EmptyParameters, BoundaryRuntime, BaseBoundary>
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
