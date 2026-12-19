#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class Moment;

    /// Moment conjugate to a reference point rotation vector. Fields follow Jacobian column order.
    struct MomentParameters final : LoadParameters
    {
        using Model = Moment; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "Moment"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(3); }

        /// Copies the three applied moment components for one work condition.
        ///
        /// @param[in] p_moment Generalized moment [3].
        explicit MomentParameters(const torch::Tensor &p_moment = {}) { this->_pack({{p_moment, 3}}); }

        /// @return Independent moment vector [3].
        torch::Tensor get_moment() const { return this->_get_field(0, 3); }

        /// @param[in] p_moment New moment.
        void set_moment(const torch::Tensor &p_moment) { this->_set_field(0, 3, p_moment, 3); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<MomentParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        MomentParameters clone() const { return *this; }
    };

    /// Moment conjugate to a reference point rotation vector.
    struct MomentDefinition final : LoadDefinition, std::enable_shared_from_this<MomentDefinition>
    {
        using Model = Moment;                ///< Model created by this definition.
        using Parameters = MomentParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_rp_name; ///< Reference point name.

        /// Selects the reference point that receives the applied moment.
        ///
        /// @param[in] p_rp_name Reference point name.
        explicit MomentDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        /// @return Independent MomentDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<MomentDefinition>(*this);
        }

        /// Writes the fields of MomentDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores MomentDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Moment conjugate to a reference point rotation vector.
    class Moment final : public BaseLoad
    {
    public:
        using Model = Moment;                      ///< Concrete model.
        using Definition = MomentDefinition;       ///< Persistent inputs.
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

        /// Computes the dot product of the applied moment and the reference point rotation vector.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Places the applied moment on the reference point's three rotation rows.
        ///
        /// @param[in] p_rgc Unused because the applied load is independent of displacement.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Returns the prescribed moment and an empty tangent because it is independent of the rotation vector.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

        /// Locates the three rotation rows that receive the moment.
        void prepare() override;

        /// Activates only the three rotation components of the loaded reference point.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the applied moment target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        torch::Tensor m_force_indices; ///< Active full coordinates.

        std::shared_ptr<const MomentDefinition> m_definition; ///< Retained topology.

        /// Retains the applied moment selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Moment(std::shared_ptr<const MomentDefinition> p_definition) : m_definition(std::move(p_definition)) {}

        friend struct MomentDefinition;
    };
} // namespace torchfea
