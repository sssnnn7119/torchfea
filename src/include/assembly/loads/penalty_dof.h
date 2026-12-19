#pragma once

#include "assembly/loads/base.h"

#include <string>

namespace torchfea
{
    class PenaltyDof;

    /// Scalar penalty on one local full coordinate. Fields follow Jacobian column order.
    struct PenaltyDofParameters final : LoadParameters
    {
        using Model = PenaltyDof; ///< Model accepting these targets.

        static constexpr std::string_view m_type = "PenaltyDof"; ///< Stable load and work-condition type.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        /// Checks the flat work-condition vector in Jacobian column order.
        void check_values() const override { this->_check_values(2); }

        /// Pairs a scalar stiffness with the displacement or rotation it penalizes.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_target Prescribed scalar coordinate.
        explicit PenaltyDofParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_target = {})
        {
            this->_pack({{p_k, 1}, {p_target, 1}});
        }

        /// @return Independent stiffness scalar.
        torch::Tensor get_k() const { return this->_get_field(0, 1); }

        /// @param[in] p_k New stiffness.
        void set_k(const torch::Tensor &p_k) { this->_set_field(0, 1, p_k, 2); }

        /// @return Independent target scalar.
        torch::Tensor get_target() const { return this->_get_field(1, 1); }

        /// @param[in] p_target New target.
        void set_target(const torch::Tensor &p_target) { this->_set_field(1, 1, p_target, 2); }

        /// @param[in] p_device Destination device, CPU for result snapshots.
        /// @return Independent targets detached from the input graph.
        std::shared_ptr<const LoadParameters> detached_copy(torch::Device p_device = torch::kCPU) const override
        {
            return this->_detached_copy<PenaltyDofParameters>(p_device);
        }

        /// @return Independent parameters retaining the input graph.
        PenaltyDofParameters clone() const { return *this; }
    };

    /// Scalar penalty on one local full coordinate.
    struct PenaltyDofDefinition final : LoadDefinition, std::enable_shared_from_this<PenaltyDofDefinition>
    {
        using Model = PenaltyDof;                ///< Model created by this definition.
        using Parameters = PenaltyDofParameters; ///< Parameters supplied by a work condition.

        static constexpr std::string_view m_type = Parameters::m_type; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        std::string m_obj_name; ///< Instance or reference point name.
        int64_t m_local_dof;    ///< Zero-based local full coordinate.
        std::string m_obj_type; ///< Target kind: auto, instance or rp.

        /// Selects one local displacement or rotation for a scalar penalty.
        ///
        /// @param[in] p_obj_name Instance or reference point name.
        /// @param[in] p_local_dof Zero-based local full coordinate.
        /// @param[in] p_obj_type Target kind: auto, instance or rp.
        explicit PenaltyDofDefinition(std::string p_obj_name, int64_t p_local_dof, std::string p_obj_type = "auto")
        {
            this->m_obj_name = std::move(p_obj_name);
            this->m_local_dof = p_local_dof;
            this->m_obj_type = std::move(p_obj_type);
        }

        /// @return Independent PenaltyDofDefinition snapshot.
        std::shared_ptr<const LoadDefinition> clone() const override
        {
            return std::make_shared<PenaltyDofDefinition>(*this);
        }

        /// Writes the fields of PenaltyDofDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores PenaltyDofDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const LoadDefinition> read_fields(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<BaseLoad> _create_component() const override;
    };

    /// Scalar penalty on one local full coordinate.
    class PenaltyDof final : public BaseLoad
    {
    public:
        using Model = PenaltyDof;                  ///< Concrete model.
        using Definition = PenaltyDofDefinition;   ///< Persistent inputs.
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

        /// Returns the negative quadratic penalty for deviation from the prescribed scalar target.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates the restoring force or moment that drives the selected coordinate toward its target.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Pairs the scalar restoring force with its single diagonal derivative.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the calculation device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

        /// Resolves the target into a full displacement index and a diagonal tangent entry.
        void prepare() override;

        /// Activates the single local component selected by the penalty after mapping it to the assembly mask.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the coordinate penalty target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

    private:
        torch::Tensor m_force_indices; ///< Active full coordinates.

        std::shared_ptr<const PenaltyDofDefinition> m_definition; ///< Retained topology.

        /// Retains the coordinate penalty selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit PenaltyDof(std::shared_ptr<const PenaltyDofDefinition> p_definition)
            : m_definition(std::move(p_definition))
        {
        }

        /// @return Full coordinate selected by the penalty on the initialized assembly.
        int64_t _get_index() const;

        friend struct PenaltyDofDefinition;
    };
} // namespace torchfea
