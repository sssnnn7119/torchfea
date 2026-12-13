#pragma once

#include "component.h"

namespace torchfea
{
    class Element3D;
    class Element3DRuntime;
    class ElementEnergy;

    /// Continuous inputs of a material-independent element energy.
    struct ElementEnergyParameters : ComponentParameters
    {
        using Model = ElementEnergy; ///< Model family consuming these inputs.
    };

    /// Polymorphic configuration retained by a solid block, including after order promotion.
    struct ElementEnergyDefinition : ComponentDefinition
    {
        using Model = ElementEnergy; ///< Model family selected by this definition.

        /// @return Independent working model for one block.
        virtual std::shared_ptr<ElementEnergy> create_component() const = 0;
    };

    /// Device-local energy evaluated before the solid merges contributions at shared nodes.
    class ElementEnergyRuntime : public Runtime
    {
    public:
        using Model = ElementEnergy; ///< Model preparing this snapshot.

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Total integrated energy of this term over the block.
        virtual torch::Tensor get_potential_energy(const torch::Tensor &p_u) const = 0;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @param[in] p_tangent Whether to evaluate the second variation.
        /// @return Local force [e,a,i] and tangent [e,a,b,i,j], undefined when not requested.
        virtual std::pair<torch::Tensor, torch::Tensor> get_force_and_tangent(const torch::Tensor &p_u,
                                                                              bool p_tangent = true) const = 0;

        /// @return Owning solid geometry, valid while its device tree is alive.
        std::weak_ptr<const Element3DRuntime> get_parent() const { return this->m_parent; }

    private:
        std::weak_ptr<const Element3DRuntime> m_parent; ///< Owning integration geometry.

        /// Prepares coefficients after the reference geometry is available.
        void initialize() override = 0;

        friend class Element3D;
        friend class Element3DRuntime;
    };

    /// Optional child of a solid block. Only the parent starts runtime construction.
    class ElementEnergy : public Component
    {
    public:
        using Model = ElementEnergy;                ///< Model interface.
        using Definition = ElementEnergyDefinition; ///< Persistent configuration.
        using Parameters = ElementEnergyParameters; ///< Working inputs.
        using Runtime = ElementEnergyRuntime;       ///< Prepared solid response.

        /// @return Solid owning this response.
        std::weak_ptr<const Element3D> get_parent() const { return this->m_parent; }

    private:
        std::weak_ptr<const Element3D> m_parent; ///< Non-owning model link.

        /// @param[in] p_device Device selected by the parent solid.
        /// @return Uninitialized snapshot for this block.
        virtual std::shared_ptr<ElementEnergyRuntime> create_runtime(torch::Device p_device) = 0;

        friend class Element3D;
    };
} // namespace torchfea
