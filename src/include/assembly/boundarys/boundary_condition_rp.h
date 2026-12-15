#pragma once

#include "assembly/boundarys/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class BoundaryConditionRp;

    /// Continuous inputs of BoundaryConditionRp, currently empty.
    struct BoundaryConditionRpParameters final : BoundaryParameters
    {
        using Model = BoundaryConditionRp; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        BoundaryConditionRpParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        BoundaryConditionRpParameters detached() const { return *this; }
    };

    /// Prescribed translation or rotation components of a reference point.
    struct BoundaryConditionRpDefinition final : BoundaryDefinition,
                                                 std::enable_shared_from_this<BoundaryConditionRpDefinition>
    {
        using Model = BoundaryConditionRp; ///< Model created by this definition.

        static constexpr std::string_view m_type = "BoundaryConditionRp"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_rp_name;                      ///< Registered reference point.
        std::vector<int64_t> m_components;          ///< Selected local components.
        BoundaryConditionRpParameters m_parameters; ///< Initial component inputs.

        /// Selects reference-point components fixed at zero.
        ///
        /// @param[in] p_rp_name Reference point name.
        /// @param[in] p_components Components in [0,6), translations followed by rotations.
        BoundaryConditionRpDefinition(std::string p_rp_name, std::vector<int64_t> p_components = {0, 1, 2, 3, 4, 5})
            : m_rp_name(std::move(p_rp_name)), m_components(std::move(p_components))
        {
        }

        /// Creates a boundary on the selected translations and rotations of a reference point.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;

        /// Writes the fields of BoundaryConditionRpDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores BoundaryConditionRpDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const BoundaryDefinition> read_fields(archive::Reader &p_in);
    };

    /// Reference-point boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryConditionRp final : public BaseBoundary
    {
    public:
        using Model = BoundaryConditionRp;                ///< Concrete model.
        using Definition = BoundaryConditionRpDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionRpParameters; ///< Working inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseBoundary> shallow_copy(torch::Device p_device) const override;

        /// Borrows the persistent definition of this reference point boundary without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Returns the empty parameter record used by this reference point boundary.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Accepts the empty input record for this reference point boundary without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

    private:
        std::shared_ptr<const BoundaryConditionRpDefinition> m_definition; ///< Retained topology.

        /// Retains the reference point boundary definition.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryConditionRp(std::shared_ptr<const BoundaryConditionRpDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Expands the prescribed components into full-coordinate indices for the fixed mask.
        void build_dofs() override;

        friend struct BoundaryConditionRpDefinition;
    };
} // namespace torchfea
