#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class BodyForce;

    /// Uniform volume force in global coordinates. Fields follow Jacobian column order.
    struct BodyForceParameters final : LoadParameters
    {
        using Model = BodyForce; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "BodyForce"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(3); }

        /// Copies the global force per unit reference volume for one work condition.
        ///
        /// @param[in] p_force_density Force per reference volume [3].
        explicit BodyForceParameters(const torch::Tensor &p_force_density = torch::tensor({0., 0., -9.81e-6},
                                                                                          torch::kDouble))
        {
            this->_pack({{p_force_density, 3}});
        }

        /// @return Independent force density vector [3].
        torch::Tensor get_force_density() const { return this->_get_field(0, 3); }

        /// @param[in] p_force_density New force density.
        void set_force_density(const torch::Tensor &p_force_density) { this->_set_field(0, 3, p_force_density, 3); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<BodyForceParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        BodyForceParameters clone() const { return *this; }
    };

    /// Uniform volume force in global coordinates.
    struct BodyForceDefinition final : LoadDefinition, std::enable_shared_from_this<BodyForceDefinition>
    {
        using Model = BodyForce;                ///< Model created by this definition.
        using Parameters = BodyForceParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_instance_name; ///< Instance name.
        std::string m_element_name;  ///< Solid block name.

        /// Selects the volume element block of one instance to receive the body force.
        ///
        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_element_name Solid block name.
        explicit BodyForceDefinition(std::string p_instance_name, std::string p_element_name)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_element_name = std::move(p_element_name);
        }

        /// @return Independent BodyForceDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<BodyForceDefinition>(*this);
        }

        /// Writes the fields of BodyForceDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores BodyForceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Uniform volume force in global coordinates.
    class BodyForce final : public BaseLoad
    {
    public:
        using Model = BodyForce;                   ///< Concrete model.
        using Definition = BodyForceDefinition;    ///< Persistent inputs.
        using Parameters = Definition::Parameters; ///< Work-condition parameters.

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

        /// Computes the work of the integrated body forces at the current nodal positions.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Distributes the current force density to nodes using the integrated reference volume.
        ///
        /// @param[in] p_rgc Unused because the applied load is independent of displacement.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Returns the integrated body force and an empty tangent because the reference volumes are fixed.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

        /// Integrates shape functions over the reference volume and combines the weights at shared nodes.
        void prepare() override;

        /// Activates the translations used by the selected volume element block on its target instance.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the body force target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        torch::Tensor m_force_indices; ///< Active full coordinates.
        torch::Tensor m_volume;        ///< Integrated shape function for each distinct loaded node.
        torch::Tensor m_reference;     ///< Global reference positions in force order.

        std::shared_ptr<const BodyForceDefinition> m_definition; ///< Retained topology.

        /// Retains the body force selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BodyForce(std::shared_ptr<const BodyForceDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        friend struct BodyForceDefinition;
    };
} // namespace torchfea
