#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SpringRpPoint;

    /// Axial spring from a reference point to a fixed position. Fields follow Jacobian column order.
    struct SpringRpPointParameters final : LoadParameters
    {
        using Model = SpringRpPoint; ///< Model accepting these targets.

        torch::Tensor m_k; ///< Scalar stiffness.
        torch::Tensor m_point; ///< Fixed global position [3].
        torch::Tensor m_rest_length; ///< Optional relaxed length, inferred from reference positions when omitted.

        /// Pairs the spring stiffness with its fixed anchor and optional rest length.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_point Fixed global position [3].
        /// @param[in] p_rest_length Optional relaxed length, inferred from reference positions when omitted.
        explicit SpringRpPointParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_point = {},
                                         const torch::Tensor &p_rest_length = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_point = _clone_tensor(p_point);
            this->m_rest_length = _clone_tensor(p_rest_length);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        SpringRpPointParameters(const SpringRpPointParameters &p_source)
            : SpringRpPointParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        SpringRpPointParameters(SpringRpPointParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        SpringRpPointParameters &operator=(SpringRpPointParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        SpringRpPointParameters &operator=(const SpringRpPointParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the anchored spring targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SpringRpPointParameters>(
                _detach_tensor(this->m_k), _detach_tensor(this->m_point), _detach_tensor(this->m_rest_length));
        }

        /// Copies the anchored spring fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        SpringRpPointParameters clone() const
        {
            return SpringRpPointParameters(this->m_k, this->m_point, this->m_rest_length);
        }

        /// Writes the persistent fields of SpringRpPointParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SpringRpPointParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Axial spring from a reference point to a fixed position.
    struct SpringRpPointDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpPointDefinition>
    {
        using Model = SpringRpPoint; ///< Model created by this definition.

        std::string m_rp_name; ///< Reference point name.

        /// Selects the moving end of a spring whose fixed anchor is supplied by the work condition.
        ///
        /// @param[in] p_rp_name Reference point name.
        explicit SpringRpPointDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        /// Creates the anchored spring model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of SpringRpPointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SpringRpPointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for SpringRpPoint.
    class SpringRpPointRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = SpringRpPoint; ///< Owner of this runtime.

        /// Activates the moving endpoint's three translations. The fixed endpoint owns no coordinates.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Sets stiffness and anchor position, using the initial endpoint distance when no rest length is
        /// supplied.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Uses the full anchored spring target throughout the step, independently of the parent and trial
        /// fraction.
        ///
        /// @param[in] p_start Ignored for this passive interaction.
        /// @param[in] p_target Absolute parameters for the entire step.
        /// @param[in] p_alpha Trial fraction, ignored for this interaction.
        /// @return A parameter record with the full target values.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

        /// Computes the negative elastic energy from the current distance to the fixed anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Computes the axial reaction on the moving reference point toward or away from the anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Linearizes the endpoint force with respect to its three translations while holding the anchor fixed.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const SpringRpPointDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        SpringRpPointParameters m_parameters; ///< Initial inputs consumed during geometry preparation.
        torch::Tensor m_force_indices; ///< Active full coordinates.
        torch::Tensor m_reference; ///< Reference point location.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        SpringRpPointRuntime(torch::Device p_device, std::shared_ptr<const SpringRpPointDefinition> p_definition,
                             const SpringRpPointParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing SpringRpPoint definition.");
        }

        /// Computes the current vector from the displaced reference point to the fixed anchor.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// Resolves the axial spring force at the moving endpoint and optionally its displacement derivative.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Caches the moving endpoint's position and its three translation rows.
        void initialize() override;

        /// Shares the prepared anchored spring geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SpringRpPointRuntime>(*this);
        }

        friend class SpringRpPoint;
    };

    /// Axial spring from a reference point to a fixed position.
    class SpringRpPoint final : public BaseLoad
    {
    public:
        using Model = SpringRpPoint; ///< Concrete model.
        using Definition = SpringRpPointDefinition; ///< Persistent inputs.
        using Parameters = SpringRpPointParameters; ///< Working inputs.
        using Runtime = SpringRpPointRuntime; ///< Prepared snapshot.

        /// Reads the anchored spring target selection independently of the active work condition.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Copies the supplied parameters for the next runtime build. Existing runtimes keep their values.
        ///
        /// @param[in] p_parameters Working inputs copied with their autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing anchored spring runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared anchored spring for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's anchored spring runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const SpringRpPointDefinition> m_definiition; ///< Retained topology.
        SpringRpPointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SpringRpPointRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the anchored spring selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpPoint(std::shared_ptr<const SpringRpPointDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// Registers the load on this device before any global coordinates are assigned.
        ///
        /// @param[in] p_device Calculation device.
        /// @return Lightweight load runtime.
        std::shared_ptr<BaseLoadRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(
                new Runtime(p_device, this->m_definiition, this->m_parameters));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct SpringRpPointDefinition;
    };
} // namespace torchfea
