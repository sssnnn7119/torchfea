#pragma once

#include "assembly/constraints/base.h"

#include <memory>
#include <string>
#include <utility>

namespace torchfea
{
    class Couple;

    /// Continuous inputs of Couple, currently empty.
    struct CoupleParameters final : ConstraintParameters
    {
        using Model = Couple; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        CoupleParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        CoupleParameters detached() const { return *this; }
    };

    /// Rigid attachment of instance nodes to one reference point.
    struct CoupleDefinition final : ConstraintDefinition, std::enable_shared_from_this<CoupleDefinition>
    {
        using Model = Couple; ///< Model created by this definition.

        static constexpr std::string_view m_type = "Couple"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_instance_name;   ///< Dependent instance.
        std::string m_node_set_name;   ///< Dependent node set.
        std::string m_rp_name;         ///< Driving reference point.
        CoupleParameters m_parameters; ///< Initial component inputs.

        /// Defines a finite-rotation rigid attachment to a reference point.
        ///
        /// @param[in] p_instance_name Registered instance name.
        /// @param[in] p_node_set_name Node set on the referenced part.
        /// @param[in] p_rp_name Driving reference point.
        CoupleDefinition(std::string p_instance_name, std::string p_node_set_name, std::string p_rp_name)
            : m_instance_name(std::move(p_instance_name)), m_node_set_name(std::move(p_node_set_name)),
              m_rp_name(std::move(p_rp_name))
        {
        }

        /// Creates a rigid coupling whose node and reference point indices are resolved during numbering.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseConstraint> create_component() const override;

        /// Writes the fields of CoupleDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores CoupleDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const ConstraintDefinition> read_fields(archive::Reader &p_in);
    };

    /// Rigid-coupling inputs for assembly numbering and kinematic calculations.
    class Couple final : public BaseConstraint
    {
    public:
        using Model = Couple;                ///< Concrete model.
        using Definition = CoupleDefinition; ///< Persistent inputs.
        using Parameters = CoupleParameters; ///< Working inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseConstraint> shallow_copy(torch::Device p_device) const override;

        /// Computes the reference lever arms from the current placement and reference point.
        /// @return Independent offsets [coupled node,3] retaining the geometry graph.
        torch::Tensor get_offsets() const;

        /// Computes offsets from the placement and reference point in this CPU tree.
        void prepare() override;

        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in,out] p_rgc Full coordinates with upstream relations applied, updated at dependent rows.
        void modify_RGC(torch::Tensor &p_rgc) const override;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @param[in,out] p_force Full residual, modified by the kinematic pullback.
        /// @param[in,out] p_indices COO row and column indices [2,nnz], undefined for a force-only pullback.
        /// @param[in,out] p_values COO tangent entries [nnz], modified by the kinematic pullback.
        void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override;

        /// Borrows the persistent definition of this rigid coupling without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Returns the empty parameter record used by this rigid coupling.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Accepts the empty input record for this rigid coupling without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

    private:
        torch::Tensor m_offsets; ///< Reference offsets from the master [node,3].

        std::shared_ptr<const CoupleDefinition> m_definition; ///< Retained topology.

        /// Retains the rigid coupling definition.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Couple(std::shared_ptr<const CoupleDefinition> p_definition) : m_definition(std::move(p_definition)) {}

        /// @return Lever arms from the current placement, independent of the previous preparation.
        torch::Tensor _compute_offsets() const;

        /// Maps the selected nodes and their driving reference point into full coordinates.
        void build_dofs() override;

        friend struct CoupleDefinition;
    };
} // namespace torchfea
