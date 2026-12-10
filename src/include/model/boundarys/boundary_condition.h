#pragma once
#include "model/boundarys/base.h"
namespace torchfea
{
    /// Zero prescribed displacements on selected local components of a node set.
    struct BoundaryConditionDefinition final : BoundaryDefinition
    {
        /// @param[in] p_instance Name of target instance.
        /// @param[in] p_set Name of local node set.
        /// @param[in] p_components Cartesian components to eliminate.
        BoundaryConditionDefinition(std::string p_instance,
                                    std::string p_set,
                                    std::vector<int64_t> p_components)
            : m_instance(std::move(p_instance)),
              m_set(std::move(p_set)),
              m_components(std::move(p_components))
        {
        }
        std::unique_ptr<BaseBoundary> build() const override;
        std::string m_instance;             ///< Target instance.
        std::string m_set;                  ///< Target node set.
        std::vector<int64_t> m_components;  ///< Zero-based Cartesian component numbers.
    };
    /// Eliminates prescribed components from the independent coordinate vector.
    class BoundaryCondition final
        : public TypedComponent<BoundaryConditionDefinition, EmptyParameters, BaseBoundary>
    {
    public:
        using TypedComponent::TypedComponent;
        void update(const Assembler &p_assembler) override;
        const torch::Tensor &get_output_dofs() const override
        {
            return this->m_indices;
        }

    private:
        torch::Tensor m_indices;  ///< Flattened global prescribed indices.
    };
}  // namespace torchfea
