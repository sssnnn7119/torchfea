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

    /// Placement and coordinate mapping for one instance of a shared part calculation snapshot.
    struct InstanceRuntime
    {
        torch::Tensor m_rotation_matrix;            ///< Reference placement rotation [3,3].
        torch::Tensor m_translation;                ///< Reference placement translation [3].
        std::shared_ptr<const PartRuntime> m_part;  ///< Shared immutable part calculation snapshot.
        int64_t m_offset = 0;                       ///< Instance start in the full displacement vector.
    };

    /// Computes strain energy, internal force and tangent of a placed mesh.
    class Instance final
        : public TypedComponent<InstanceDefinition, InstanceParameters, InstanceRuntime, EnergyProvider>
    {
    public:
        /// Constructs a named calculation instance of a shared part.
        ///
        /// @param[in] p_name Registry key for this instance.
        /// @param[in] p_definition Shared source part directly retained by this placement.
        /// @param[in] p_parameters Continuous rigid placement inputs copied with their graphs.
        Instance(std::string p_name, InstanceDefinition p_definition, const InstanceParameters &p_parameters);

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override;

        /// Provides the source part directly retained by this instance definition.
        ///
        /// @return Shared source model borrowed for the lifetime of the current instance definition.
        const Part &get_part() const;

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

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;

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
        std::string m_name;  ///< Instance name in the assembly definition.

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
}  // namespace torchfea
