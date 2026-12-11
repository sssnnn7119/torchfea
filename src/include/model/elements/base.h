#pragma once

#include "model/elements/materials/base.h"
#include "model/energy_provider.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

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
        /// Defines a solid block by its local connectivity and constitutive model.
        ///
        /// @param[in] p_elems Zero-based local node indices, one equally sized row per element.
        /// @param[in] p_material Constitutive model owned by this block.
        ElementDefinition(std::vector<std::vector<int64_t>> p_elems,
                          std::shared_ptr<MaterialsBase> p_material)
            : m_elems(std::move(p_elems)), m_material(std::move(p_material))
        {
        }
        std::vector<std::vector<int64_t>> m_elems;  ///< Local connectivity; row width matches the solid type.
        std::shared_ptr<MaterialsBase> m_material;  ///< Material assigned to these elements.
    };

    /// Instance-local integration geometry for one solid block.
    struct ElementRuntime
    {
        SolidQuadrature m_quadrature;     ///< Natural-coordinate integration rule for this block.
        torch::Tensor m_jacobian;         ///< Reference maps [element,q,3,3].
        torch::Tensor m_indices;          ///< Global displacement indices [element,node,3].
        torch::Tensor m_tangent_indices;  ///< Cached full COO tangent indices [2,nnz].
        torch::Tensor m_gradients;        ///< Spatial shape gradients [element,q,node,3].
        torch::Tensor m_weights;          ///< Reference-volume weights [element,q].
        std::shared_ptr<const MaterialsBase> m_material;  ///< Constitutive model for this block.
    };

    /// Parent of solid element types supplying their natural-coordinate rule.
    class BaseElement
        : public TypedComponent<ElementDefinition, EmptyParameters, ElementRuntime, EnergyProvider>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Creates a calculation component using an existing natural integration rule.
        ///
        /// @param[in] p_definition Connectivity and material of the source element block.
        /// @param[in] p_quadrature Read-only natural integration rule retained by tensor handles.
        /// @param[in] p_parameters Independent continuous inputs of this element block.
        BaseElement(ElementDefinition p_definition, const SolidQuadrature &p_quadrature,
                    const EmptyParameters &p_parameters = {});

        /// Copies the cached reference isoparametric mapping Jacobians.
        ///
        /// @return Independent graph-connected reference maps [element,q,3,3].
        torch::Tensor get_jacobian() const;

        /// Copies the cached reference shape-function gradients.
        ///
        /// @return Independent graph-connected shape gradients [element,q,node,3].
        torch::Tensor get_gradients() const;

        /// Copies the cached reference-volume quadrature weights.
        ///
        /// @return Independent graph-connected reference-volume weights [element,q].
        torch::Tensor get_weights() const;

        /// Provides the natural-coordinate integration rule for this solid type.
        ///
        /// @return Natural-coordinate integration rule.
        virtual const SolidQuadrature &quadrature() const;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_nodes Reference coordinates [node,3].
        /// @param[in] p_offset Start of this instance in the full displacement vector.
        void update(const torch::Tensor &p_nodes, int64_t p_offset);

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Independent full-coordinate mask.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Integrated strain energy of this element block.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Internal force contributions in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Internal force and consistent tangent.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        /// Evaluates deformation gradients using the current full displacements.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Deformation gradients [element,q,3,3].
        torch::Tensor _deformation(const torch::Tensor &p_rgc) const;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return Internal force and optional tangent from the same state.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };
}  // namespace torchfea
