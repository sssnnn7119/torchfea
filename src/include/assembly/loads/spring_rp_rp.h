#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SpringRpRp;

    /// Axial spring between two reference points. Fields follow Jacobian column order.
    struct SpringRpRpParameters final : LoadParameters
    {
        using Model = SpringRpRp; ///< Model accepting these targets.

        torch::Tensor m_k; ///< Scalar stiffness.
        torch::Tensor m_rest_length; ///< Optional relaxed length, inferred from reference positions when omitted.

        /// Sets the axial stiffness and optional unloaded distance between the moving endpoints.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_rest_length Unloaded length. Omit it or use a negative value for the initial separation.
        explicit SpringRpRpParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_rest_length = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_rest_length = _clone_tensor(p_rest_length);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        SpringRpRpParameters(const SpringRpRpParameters &p_source)
            : SpringRpRpParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        SpringRpRpParameters(SpringRpRpParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        SpringRpRpParameters &operator=(SpringRpRpParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        SpringRpRpParameters &operator=(const SpringRpRpParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the two-point spring targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SpringRpRpParameters>(_detach_tensor(this->m_k),
                                                          _detach_tensor(this->m_rest_length));
        }

        /// Copies the two-point spring fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        SpringRpRpParameters clone() const { return SpringRpRpParameters(this->m_k, this->m_rest_length); }

        /// Writes the persistent fields of SpringRpRpParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SpringRpRpParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Axial spring between two reference points.
    struct SpringRpRpDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpRpDefinition>
    {
        using Model = SpringRpRp; ///< Model created by this definition.

        std::string m_rp_name1; ///< First reference point.
        std::string m_rp_name2; ///< Second reference point.

        /// Connects two moving reference points with an axial spring.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SpringRpRpDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// Creates the two-point spring model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of SpringRpRpDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SpringRpRpDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for SpringRpRp.
    class SpringRpRpRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = SpringRpRp; ///< Owner of this runtime.

        /// Activates the translations of both spring endpoints without activating their rotations.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Sets stiffness and rest length. An omitted or negative length uses the initial endpoint distance.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Uses the full two-point spring target throughout the step, independently of the parent and trial
        /// fraction.
        ///
        /// @param[in] p_start Ignored for this passive interaction.
        /// @param[in] p_target Absolute parameters for the entire step.
        /// @param[in] p_alpha Trial fraction, ignored for this interaction.
        /// @return A parameter record with the full target values.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

        /// Computes the negative elastic energy from the current distance between the two reference points.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Applies equal and opposite axial reactions to the two displaced endpoints.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Linearizes both endpoint forces with respect to all six translations, including the change in spring
        /// direction.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const SpringRpRpDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        SpringRpRpParameters m_parameters; ///< Initial inputs consumed during geometry preparation.
        torch::Tensor m_force_indices; ///< Active full coordinates.
        torch::Tensor m_reference; ///< Reference separation.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        SpringRpRpRuntime(torch::Device p_device, std::shared_ptr<const SpringRpRpDefinition> p_definition,
                          const SpringRpRpParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing SpringRpRp definition.");
        }

        /// Computes the current vector from the first moving endpoint to the second.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// Forms equal and opposite endpoint forces and, on request, the coupled two-endpoint tangent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Caches the reference separation and the six translation rows for the spring pair.
        void initialize() override;

        /// Shares the prepared two-point spring geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SpringRpRpRuntime>(*this);
        }

        friend class SpringRpRp;
    };

    /// Axial spring between two reference points.
    class SpringRpRp final : public BaseLoad
    {
    public:
        using Model = SpringRpRp; ///< Concrete model.
        using Definition = SpringRpRpDefinition; ///< Persistent inputs.
        using Parameters = SpringRpRpParameters; ///< Working inputs.
        using Runtime = SpringRpRpRuntime; ///< Prepared snapshot.

        /// Reads the two-point spring target selection independently of the active work condition.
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

        /// Accesses the existing two-point spring runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared two-point spring for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's two-point spring runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const SpringRpRpDefinition> m_definiition; ///< Retained topology.
        SpringRpRpParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SpringRpRpRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the two-point spring selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpRp(std::shared_ptr<const SpringRpRpDefinition> p_definition)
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

        friend struct SpringRpRpDefinition;
    };
} // namespace torchfea
