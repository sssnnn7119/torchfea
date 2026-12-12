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

        /// @return Independent working parameters.
        CoupleParameters clone() const { return *this; }

        /// @return Independent initial parameters.
        CoupleParameters detached() const { return *this; }
    };

    /// Rigid attachment of instance nodes to one reference point.
    struct CoupleDefinition final : ConstraintDefinition, std::enable_shared_from_this<CoupleDefinition>
    {
        using Model = Couple; ///< Model created by this definition.

        std::string m_instance;  ///< Dependent instance.
        std::string m_set;       ///< Dependent node set.
        std::string m_rp;        ///< Driving reference point.
        CoupleParameters m_parameters; ///< Initial component inputs.

        /// Defines a finite-rotation rigid attachment to a reference point.
        ///
        /// @param[in] p_instance Registered instance name.
        /// @param[in] p_set Node set on the referenced part.
        /// @param[in] p_rp Driving reference point.
        CoupleDefinition(std::string p_instance, std::string p_set, std::string p_rp)
            : m_instance(std::move(p_instance)), m_set(std::move(p_set)), m_rp(std::move(p_rp))
        {
        }

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseConstraint> create_component() const override;
    };

    /// Standalone finite-rotation rigid kinematics and consistent residual and tangent mappings.
    class CoupleRuntime final : public BaseConstraintRuntime
    {
    public:
        using Model = Couple; ///< Model preparing this snapshot.

        torch::Tensor m_offsets;  ///< Reference offsets from the master [node,3].
        torch::Tensor m_nodes;    ///< Full dependent coordinate indices [node,3].
        torch::Tensor m_rp;       ///< Master indices [6].

        /// Prepares independent rigid offsets and coordinate indices.
        ///
        /// @param[in] p_definition Instance node selection and driving reference point.
        /// @param[in] p_runtime Assembly providing placed nodes, reference position and coordinate ranges.
        /// @param[in] p_parameters Empty input record for this definition.
        CoupleRuntime(const CoupleDefinition &p_definition, const CoupleParameters &p_parameters, const AssemblyRuntime &p_runtime);

        /// Provides the full-coordinate indices read by the kinematic relation.
        ///
        /// @return Full-coordinate indices of the driving reference point, int64.
        torch::Tensor get_input_dofs() const override;

        /// Provides the full-coordinate indices prescribed by this component.
        ///
        /// @return Flattened full-coordinate indices of dependent or fixed components, int64.
        torch::Tensor get_output_dofs() const override;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Full displacements with the rigid-coupling dependent values reconstructed.
        torch::Tensor modify_RGC(const torch::Tensor &p_rgc) const override;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in,out] p_force Full residual, modified by the kinematic pullback.
        /// @param[in,out] p_indices COO row and column indices [2,nnz], undefined for a force-only pullback.
        /// @param[in,out] p_values COO tangent entries [nnz], modified by the kinematic pullback.
        void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override;
    };

    /// Rigid-coupling model inputs preparing standalone kinematic calculations.
    class Couple final : public BaseConstraint
    {
    public:
        using Model = Couple; ///< Concrete model.
        using Definition = CoupleDefinition; ///< Persistent inputs.
        using Parameters = CoupleParameters; ///< Working inputs.
        using Runtime = CoupleRuntime; ///< Prepared snapshot.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters Working inputs copied with their autograd history.
        void set_parameters(const Parameters &p_parameters) { this->m_parameters = p_parameters.clone(); }

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable concrete snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only concrete snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        /// Builds and registers this component on the assembly device.
        /// @param[in] p_runtime Assembly snapshot resolving the component's targets.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<BaseConstraintRuntime> build_runtimes(const AssemblyRuntime &p_runtime) override
        {
            const auto runtime = std::make_shared<Runtime>(
                this->get_definition(), this->m_parameters, p_runtime);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

    private:
        std::shared_ptr<const CoupleDefinition> m_definiition; ///< Retained topology.
        CoupleParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<CoupleRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Couple(std::shared_ptr<const CoupleDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct CoupleDefinition;
    };
}  // namespace torchfea
