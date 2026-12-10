#pragma once
#include "model/elements/materials/base.h"
#include "model/energy_provider.h"

namespace torchfea
{
    /// Natural-coordinate integration rule shared by blocks of the same type.
    struct SolidQuadrature
    {
        torch::Tensor m_derivatives;  ///< Shape derivatives [q,node,natural axis].
        torch::Tensor m_weights;      ///< Natural quadrature weights [q].
    };
    /// Connectivity and constitutive model owned by one solid block.
    struct ElementDefinition final : ComponentDefinition
    {
        /// @param[in] p_elems Zero-based int64 connectivity [element,node].
        /// @param[in] p_material Constitutive model owned by this block.
        ElementDefinition(torch::Tensor p_elems, std::shared_ptr<MaterialsBase> p_material)
            : m_elems(std::move(p_elems)), m_material(std::move(p_material))
        {
        }
        torch::Tensor m_elems;                      ///< Local node indices [element,node].
        std::shared_ptr<MaterialsBase> m_material;  ///< Material assigned to these elements.
    };
    /// Instance-local integration geometry for one solid block.
    struct ElementRuntime
    {
        torch::Tensor m_indices;                          ///< Global displacement indices [element,node,3].
        torch::Tensor m_tangent_indices;                  ///< Cached full COO tangent indices [2,nnz].
        torch::Tensor m_gradients;                        ///< Spatial shape gradients [element,q,node,3].
        torch::Tensor m_weights;                          ///< Reference-volume weights [element,q].
        std::shared_ptr<const MaterialsBase> m_material;  ///< Constitutive model for this block.
    };
    /// Parent of solid element types supplying their natural-coordinate rule.
    class BaseElement : public TypedComponent<ElementDefinition, EmptyParameters>
    {
    public:
        using TypedComponent::TypedComponent;
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const = 0;
        /// @param[in] p_nodes Reference coordinates [node,3].
        /// @param[in] p_offset Start of this instance in the full displacement vector.
        /// @return Geometry and global indices used by the runtime instance.
        ElementRuntime prepare(const torch::Tensor &p_nodes, int64_t p_offset) const;
    };
}  // namespace torchfea
