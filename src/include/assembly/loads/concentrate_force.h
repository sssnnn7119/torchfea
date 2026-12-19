#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class ConcentrateForce;

    /// Concentrated force on a reference point. Fields follow Jacobian column order.
    struct ConcentrateForceParameters final : LoadParameters
    {
        using Model = ConcentrateForce; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "ConcentrateForce"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(3); }

        /// Copies the three global force components for one work condition.
        ///
        /// @param[in] p_force Global force [3].
        explicit ConcentrateForceParameters(const torch::Tensor &p_force = {}) { this->_pack({{p_force, 3}}); }

        /// @return Independent force vector [3].
        torch::Tensor get_force() const { return this->_get_field(0, 3); }

        /// @param[in] p_force New force.
        void set_force(const torch::Tensor &p_force) { this->_set_field(0, 3, p_force, 3); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<ConcentrateForceParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        ConcentrateForceParameters clone() const { return *this; }
    };

    /// Concentrated force on a reference point.
    struct ConcentrateForceDefinition final : LoadDefinition, std::enable_shared_from_this<ConcentrateForceDefinition>
    {
        using Model = ConcentrateForce;                ///< Model created by this definition.
        using Parameters = ConcentrateForceParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_rp_name; ///< Reference point name.

        /// Selects the reference point that receives a force in global coordinates.
        ///
        /// @param[in] p_rp_name Reference point name.
        explicit ConcentrateForceDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        /// @return Independent ConcentrateForceDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<ConcentrateForceDefinition>(*this);
        }

        /// Writes the fields of ConcentrateForceDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores ConcentrateForceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Concentrated force on a reference point.
    class ConcentrateForce final : public BaseLoad
    {
    public:
        using Model = ConcentrateForce;                ///< Concrete model.
        using Definition = ConcentrateForceDefinition; ///< Persistent inputs.
        using Parameters = Definition::Parameters;     ///< Work-condition parameters.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<BaseLoad> shallow_copy(torch::Device p_device) const override;

        /// Prepares this load for one trial increment.
        /// @param[in] p_start Parent targets, null at a root.
        /// @param[in] p_target Absolute targets for this step.
        /// @param[in] p_alpha Progress from parent to target.
        /// @return Independent parameters for the current work condition.
        std::shared_ptr<LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                               const LoadParameters &p_target,
                                                               double p_alpha) const override;

        /// Computes the work of the applied force through the reference point translation.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Places the applied force on the reference point's three translation rows.
        ///
        /// @param[in] p_rgc Unused because the applied load is independent of displacement.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Returns the prescribed force and an empty tangent because the force is displacement independent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

        /// Locates the three translation rows that receive the force.
        void prepare() override;

        /// Activates all three translations of the loaded reference point, including axes with zero force.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the concentrated force target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        torch::Tensor m_force_indices; ///< Active full coordinates.

        std::shared_ptr<const ConcentrateForceDefinition> m_definition; ///< Retained topology.

        /// Retains the concentrated force selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ConcentrateForce(std::shared_ptr<const ConcentrateForceDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        friend struct ConcentrateForceDefinition;
    };
} // namespace torchfea
