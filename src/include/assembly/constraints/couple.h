#pragma once

#include "assembly/constraints/base.h"

#include <memory>
#include <string>
#include <unordered_map>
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

        std::string m_instance_name; ///< Dependent instance.
        std::string m_node_set_name; ///< Dependent node set.
        std::string m_rp_name; ///< Driving reference point.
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

        /// Writes the persistent fields of CoupleDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores CoupleDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const ConstraintDefinition> deserialize(archive::Reader &p_in);
    };

    /// Finite-rotation rigid kinematics and consistent residual and tangent mappings.
    class CoupleRuntime final : public BaseConstraintRuntime
    {
    public:
        using Model = Couple; ///< Model preparing this snapshot.

        torch::Tensor m_offsets; ///< Reference offsets from the master [node,3].
        torch::Tensor m_node_indices; ///< Full dependent coordinate indices [node,3].
        torch::Tensor m_rp_indices; ///< Master indices [6].

        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in,out] p_rgc Full coordinates with upstream relations applied, updated at dependent rows.
        void modify_RGC(torch::Tensor &p_rgc) const override;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in,out] p_force Full residual, modified by the kinematic pullback.
        /// @param[in,out] p_indices COO row and column indices [2,nnz], undefined for a force-only pullback.
        /// @param[in,out] p_values COO tangent entries [nnz], modified by the kinematic pullback.
        void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override;

    private:
        std::shared_ptr<const CoupleDefinition> m_constraint_def; ///< Immutable targets for numbering.

        /// Creates the kinematic runtime on the same device as the prepared geometry.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @param[in] p_definition Driving point and dependent node selection.
        CoupleRuntime(torch::Device p_device, std::shared_ptr<const CoupleDefinition> p_definition);

        /// Computes the reference lever arms for the numbered rigid coupling.
        void initialize() override;

        /// Maps the selected nodes and their driving reference point into full coordinates.
        void build_dofs() override;

        friend class Couple;
    };

    /// Rigid-coupling inputs for assembly numbering and kinematic calculations.
    class Couple final : public BaseConstraint
    {
    public:
        using Model = Couple; ///< Concrete model.
        using Definition = CoupleDefinition; ///< Persistent inputs.
        using Parameters = CoupleParameters; ///< Working inputs.
        using Runtime = CoupleRuntime; ///< Prepared snapshot.

        /// Borrows the persistent definition of this rigid coupling without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this rigid coupling.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this rigid coupling without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing rigid coupling runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared rigid coupling for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's rigid coupling runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const CoupleDefinition> m_definiition; ///< Retained topology.
        CoupleParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<CoupleRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the rigid coupling definition and initializes its working inputs.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Couple(std::shared_ptr<const CoupleDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Registers the coupling runtime before resolving the driver and dependent coordinates.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<BaseConstraintRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(p_device, this->m_definiition));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct CoupleDefinition;
    };
}  // namespace torchfea
