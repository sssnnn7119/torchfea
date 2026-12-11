#pragma once

#include "part/part.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Named placement of one shared mesh.
    struct InstanceDefinition final : ComponentDefinition
    {
        /// Selects the shared part referenced by an instance.
        ///
        /// @param[in] p_part Shared source part directly retained by this placement.
        explicit InstanceDefinition(std::shared_ptr<Part> p_part) : m_part(std::move(p_part))
        {
        }
        std::shared_ptr<Part> m_part;  ///< Shared source part referenced directly by this placement.
    };

    /// Continuous rigid placement inputs.
    struct InstanceParameters final : ComponentParameters
    {
        /// Copies optional translation and rotation inputs into isolated storage.
        ///
        /// @param[in] p_translation Floating translation [3], undefined for zero.
        /// @param[in] p_rotation Floating rotation vector [3] in radians, undefined for identity.
        explicit InstanceParameters(const torch::Tensor &p_translation = {},
                                    const torch::Tensor &p_rotation = {})
            : m_translation(_clone_tensor(p_translation)), m_rotation(_clone_tensor(p_rotation))
        {
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent placement inputs retaining their autograd graphs.
        InstanceParameters clone() const
        {
            return InstanceParameters(this->m_translation, this->m_rotation);
        }
        torch::Tensor m_translation;  ///< Translation [3], undefined for zero.
        torch::Tensor m_rotation;     ///< Rotation vector [3], undefined for identity.
    };

    /// Standalone placement, coordinate mapping, strain energy, force and tangent of one part instance.
    class InstanceRuntime final : public EnergyProvider
    {
    public:
        torch::Tensor m_rotation_matrix;            ///< Reference placement rotation [3,3].
        torch::Tensor m_translation;                ///< Reference placement translation [3].
        std::shared_ptr<const PartRuntime> m_part_runtime;  ///< Shared immutable part calculation snapshot.
        std::shared_ptr<Part>
            m_source_part;     ///< Source mesh retained for topology selection during preparation.
        int64_t m_offset = 0;  ///< Instance start in the full displacement vector.

        /// Borrows the source mesh used for topology selection during runtime preparation.
        ///
        /// @return Source part retained for this runtime's lifetime; numerical methods use prepared data.
        const Part &get_part() const;

        /// Prepares an independent placement using the selected part calculation snapshot.
        ///
        /// @param[in] p_definition Source part selection retained for topology queries.
        /// @param[in] p_parameters Translation and rotation inputs copied before preparing the placement.
        /// @param[in] p_name Instance key used to resolve its full-coordinate range.
        /// @param[in] p_runtime Assembly providing the device and coordinate range.
        /// @param[in] p_part_runtime Part geometry shared by placements on this device.
        InstanceRuntime(const InstanceDefinition &p_definition, const InstanceParameters &p_parameters,
                    const std::string &p_name, const AssemblyRuntime &p_runtime,
                        std::shared_ptr<const PartRuntime> p_part_runtime);

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override;

        /// Retains the part calculation snapshot used by this instance.
        ///
        /// @return Shared read-only reference calculations, or null before the first successful update.
        std::shared_ptr<const PartRuntime> get_part_runtime() const;

        /// Computes placed reference coordinates from the shared part nodes and this placement.
        ///
        /// @return Fresh graph-connected coordinates [node,3], computed on demand on the runtime device.
        torch::Tensor get_nodes() const;

        /// Copies the initialized reference placement rotation.
        ///
        /// @return Independent rotation matrix [3,3], retaining the placement input graph.
        torch::Tensor get_rotation_matrix() const;

        /// Copies the initialized reference placement translation.
        ///
        /// @return Independent translation [3], retaining the placement input graph.
        torch::Tensor get_translation() const;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        /// Maps this instance's full displacements into the shared part reference frame.
        ///
        /// @param[in] p_rgc Full displacement vector on the runtime device, float64.
        /// @return Flat part-local displacements retaining displacement and placement graphs.
        torch::Tensor _local_coordinates(const torch::Tensor &p_rgc) const;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Force entries and an optional consistent COO tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Placement inputs preparing independent calculations for one shared reference mesh.
    class Instance final : public TypedComponent<InstanceDefinition, InstanceParameters, InstanceRuntime, AssemblyComponent<InstanceRuntime>>
    {
    public:
        /// Constructs a named calculation instance of a shared part.
        ///
        /// @param[in] p_name Registry key for this instance.
        /// @param[in] p_definition Shared source part directly retained by this placement.
        /// @param[in] p_parameters Continuous rigid placement inputs copied with their graphs.
        Instance(std::string p_name, InstanceDefinition p_definition, const InstanceParameters &p_parameters);

        /// Provides the source part directly retained by this instance definition.
        ///
        /// @return Shared source model borrowed for the lifetime of the current instance definition.
        const Part &get_part() const;

        using AssemblyComponent<InstanceRuntime>::build_runtimes;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Shared placement runtime on the parent device.
        std::shared_ptr<InstanceRuntime> build_runtimes(const AssemblyRuntime &p_runtime, RuntimeBuild &p_build) override;

    private:
        std::string m_name;  ///< Instance name in the assembly definition.
    };
}  // namespace torchfea
