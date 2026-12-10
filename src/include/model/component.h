#pragma once
#include <torch/types.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace torchfea
{
    class Assembler;

    /// Persistent topology and names of referenced components.
    struct ComponentDefinition
    {
        virtual ~ComponentDefinition() = default;
    };
    /// Continuous tensor inputs, retaining the caller's autograd history.
    struct ComponentParameters
    {
        virtual ~ComponentParameters() = default;
    };
    /// Parameters of a component with no continuous inputs.
    struct EmptyParameters final : ComponentParameters
    {
    };

    /// Shared protocol for editing a component and refreshing its runtime.
    class Component
    {
    public:
        virtual ~Component() = default;
        /// @return Persistent topology and references.
        virtual const ComponentDefinition &get_definition() const = 0;
        /// @param[in] p_definition New definition of the same concrete type.
        virtual void set_definition(const ComponentDefinition &p_definition) = 0;
        /// @return Current differentiable inputs, by reference.
        virtual const ComponentParameters &get_parameters() const = 0;
        /// @param[in] p_parameters New inputs of the expected concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;
        /// @param[in] p_assembler Current runtime resolving named targets.
        virtual void update(const Assembler &p_assembler) = 0;
        /// @return Number of full coordinates owned by the component.
        virtual int get_num_rgc_dofs() const
        {
            return 0;
        }
        /// @param[in,out] p_mask Boolean mask of independent coordinates.
        virtual void set_required_DoFs(torch::Tensor &p_mask) const
        {
        }
    };

    /// Stores a component's concrete definition and parameters by value.
    /// @tparam D Persistent definition type.
    /// @tparam P Tensor parameter type.
    /// @tparam B Component category.
    template <class D, class P, class B = Component>
    class TypedComponent : public B
    {
    public:
        /// @param[in] p_definition Persistent topology and references.
        /// @param[in] p_parameters Differentiable tensor inputs.
        explicit TypedComponent(D p_definition, P p_parameters = {})
            : m_definition(std::move(p_definition)), m_parameters(std::move(p_parameters))
        {
        }
        const D &get_definition() const final
        {
            return this->m_definition;
        }
        const P &get_parameters() const final
        {
            return this->m_parameters;
        }
        void set_definition(const ComponentDefinition &p_definition) final
        {
            const auto *definition = dynamic_cast<const D *>(&p_definition);
            TORCH_CHECK(definition, "Unexpected component definition type.");
            this->m_definition = *definition;
        }
        void set_parameters(const ComponentParameters &p_parameters) final
        {
            const auto *parameters = dynamic_cast<const P *>(&p_parameters);
            TORCH_CHECK(parameters, "Unexpected parameters for component: ", typeid(D).name());
            this->m_parameters = *parameters;
        }
        void update(const Assembler &) override
        {
        }

    private:
        D m_definition;  ///< Persistent topology and references.
        P m_parameters;  ///< Current input tensor handles.
    };
}  // namespace torchfea
