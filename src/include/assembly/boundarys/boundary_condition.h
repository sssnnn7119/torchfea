#pragma once

#include "assembly/boundarys/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    class BoundaryCondition;

    /// Continuous inputs of BoundaryCondition, currently empty.
    struct BoundaryConditionParameters final : BoundaryParameters
    {
        using Model = BoundaryCondition; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        BoundaryConditionParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        BoundaryConditionParameters detached() const { return *this; }
    };

    /// Zero prescribed displacements on selected local components of a node set.
    struct BoundaryConditionDefinition final : BoundaryDefinition,
                                               std::enable_shared_from_this<BoundaryConditionDefinition>
    {
        using Model = BoundaryCondition; ///< Model created by this definition.

        static constexpr std::string_view m_type = "BoundaryCondition"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_instance_name;              ///< Target instance.
        std::string m_node_set_name;              ///< Target node set.
        std::vector<int64_t> m_components;        ///< Zero-based Cartesian component numbers.
        BoundaryConditionParameters m_parameters; ///< Initial component inputs.

        /// Selects node-set displacement components fixed at zero.
        ///
        /// @param[in] p_instance_name Name of target instance.
        /// @param[in] p_node_set_name Name of local node set.
        /// @param[in] p_components Cartesian components to eliminate.
        BoundaryConditionDefinition(std::string p_instance_name, std::string p_node_set_name,
                                    std::vector<int64_t> p_components = {0, 1, 2})
            : m_instance_name(std::move(p_instance_name)), m_node_set_name(std::move(p_node_set_name)),
              m_components(std::move(p_components))
        {
        }

        /// Creates a boundary on the selected instance nodes for the prescribed translations.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;

        /// Writes the fields of BoundaryConditionDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores BoundaryConditionDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const BoundaryDefinition> read_fields(archive::Reader &p_in);
    };

    /// Node-set boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryCondition final : public BaseBoundary
    {
    public:
        using Model = BoundaryCondition;                ///< Concrete model.
        using Definition = BoundaryConditionDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionParameters; ///< Working inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseBoundary> shallow_copy(torch::Device p_device) const override;

        /// Borrows the persistent definition of this nodal boundary without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Returns the empty parameter record used by this nodal boundary.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Accepts the empty input record for this nodal boundary without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

    private:
        std::shared_ptr<const BoundaryConditionDefinition> m_definition; ///< Retained topology.

        /// Retains the nodal boundary definition.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryCondition(std::shared_ptr<const BoundaryConditionDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// Expands the prescribed components into full-coordinate indices for the fixed mask.
        void build_dofs() override;

        friend struct BoundaryConditionDefinition;
    };
} // namespace torchfea
