#pragma once

#include "component.h"

namespace torchfea
{
    class ReferencePoint;

    /// Undeformed position of a six-coordinate reference point.
    struct ReferencePointParameters final : ComponentParameters
    {
        using Model = ReferencePoint; ///< Model accepting these inputs.

        torch::Tensor m_node; ///< Floating global reference position [3].

        /// Copies the reference point position into isolated storage.
        ///
        /// @param[in] p_node Floating global reference position [3].
        explicit ReferencePointParameters(const torch::Tensor &p_node) : m_node(_clone_tensor(p_node)) {}

        /// Copies the reference point position into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        ReferencePointParameters(const ReferencePointParameters &p_source) : ReferencePointParameters(p_source.m_node)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        ReferencePointParameters(ReferencePointParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        ReferencePointParameters &operator=(ReferencePointParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        ReferencePointParameters &operator=(const ReferencePointParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the reference point position fields for initialization without linking the model to the source
        /// graph.
        ///
        /// @return Independent initial values with no autograd history.
        ReferencePointParameters detached() const { return ReferencePointParameters(_detach_tensor(this->m_node)); }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent position storage retaining its autograd graph.
        ReferencePointParameters clone() const { return ReferencePointParameters(this->m_node); }
    };

    /// Construction inputs for one ReferencePoint model.
    struct ReferencePointDefinition final : ComponentDefinition, std::enable_shared_from_this<ReferencePointDefinition>
    {
        using Model = ReferencePoint; ///< Model created by this definition.

        using Parent = Assembly; ///< Direct model owner.

        ReferencePointParameters m_parameters; ///< Initial parameters detached into the model.

        /// Records the initial position of a reference point independently of any loads or constraints.
        ///
        /// @param[in] p_parameters Initial reference position.
        explicit ReferencePointDefinition(ReferencePointParameters p_parameters) : m_parameters(std::move(p_parameters))
        {
        }

        /// Creates the reference point with an independent copy of its initial position.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<ReferencePoint> create_component() const;

        /// Writes the persistent fields of ReferencePointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ReferencePointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const ReferencePointDefinition> deserialize(archive::Reader &p_in);
    };

    /// Reference-point position inputs preparing independent calculation geometry.
    class ReferencePoint final : public AssemblyMember, public std::enable_shared_from_this<ReferencePoint>
    {
    public:
        using Model = ReferencePoint;                ///< Concrete model.
        using Definition = ReferencePointDefinition; ///< Persistent inputs.
        using Parameters = ReferencePointParameters; ///< Working inputs.

        torch::Tensor m_node; ///< Independent float64 reference position [3], retaining its input graph.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<ReferencePoint> shallow_copy(torch::Device p_device) const;

        /// Prepares calculation fields from the current CPU parameters.
        void prepare() override;

        /// Copies the prepared reference position or the current CPU input before preparation.
        ///
        /// @return Independent float64 position [3] on the calculation device, retaining the input graph.
        torch::Tensor get_node() const;

        /// @return Full XYZ translation indices for forces and springs at this point.
        torch::Tensor get_translation_indices() const;

        /// Reads the initial position recorded for this reference point.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters->clone(); }

        /// Copies the supplied parameters for the next preparation.
        ///
        /// @param[in] p_parameters Working inputs copied with their autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters);

    private:
        std::shared_ptr<const ReferencePointDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const ReferencePointParameters> m_parameters; ///< Independent working inputs.

        /// Creates an empty destination for shallow_copy().
        ReferencePoint() = default;

        /// Retains the definition and initializes the reference point position from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ReferencePoint(std::shared_ptr<const ReferencePointDefinition> p_definition)
            : m_definition(std::move(p_definition)),
              m_parameters(std::make_shared<Parameters>(this->m_definition->m_parameters.detached()))
        {
        }

        /// Reserves a full block even when only some components will be active.
        ///
        /// @return Three translations and three rotations.
        uint64_t _get_required_rgc_dofs() const override { return 6; }

        friend struct ReferencePointDefinition;
    };
} // namespace torchfea
