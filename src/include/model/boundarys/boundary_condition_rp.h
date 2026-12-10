#pragma once
#include "model/boundarys/base.h"
namespace torchfea
{
    /// Prescribed translation or rotation components of a reference point.
    struct BoundaryConditionRpDefinition final : BoundaryDefinition
    {
        /// @param[in] p_rp Reference point name.
        /// @param[in] p_components Components in [0,6), translations followed by rotations.
        BoundaryConditionRpDefinition(std::string p_rp, std::vector<int64_t> p_components)
            : m_rp(std::move(p_rp)), m_components(std::move(p_components))
        {
        }
        std::string m_rp;                   ///< Registered reference point.
        std::vector<int64_t> m_components;  ///< Selected local components.
        std::unique_ptr<BaseBoundary> build() const override;
    };
    /// Eliminates selected reference point degrees of freedom.
    class BoundaryConditionRp final
        : public TypedComponent<BoundaryConditionRpDefinition, EmptyParameters, BaseBoundary>
    {
    public:
        using TypedComponent::TypedComponent;
        void update(const Assembler &p_assembler) override;
        const torch::Tensor &get_output_dofs() const override
        {
            return this->m_indices;
        }

    private:
        torch::Tensor m_indices;  ///< Global coordinates selected by the definition.
    };
}  // namespace torchfea
