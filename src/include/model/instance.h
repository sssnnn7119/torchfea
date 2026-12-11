#pragma once

#include "model/part.h"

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
        /// @param[in] p_part_name Name in the part registry.
        explicit InstanceDefinition(std::string p_part_name) : m_part_name(std::move(p_part_name))
        {
        }
        std::string m_part_name;  ///< Part referenced by this instance.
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

    /// Placement geometry and element calculation components of one runtime instance.
    struct InstanceRuntime
    {
        torch::Tensor m_nodes;                               ///< Placed reference nodes [node,3].
        std::vector<std::unique_ptr<BaseElement>> m_blocks;  ///< Instance-owned element components.
    };

    /// Computes strain energy, internal force and tangent of a placed mesh.
    class Instance final
        : public TypedComponent<InstanceDefinition, InstanceParameters, InstanceRuntime, EnergyProvider>
    {
    public:
        /// Constructs a named calculation instance of a shared part.
        ///
        /// @param[in] p_name Registry key for this instance.
        /// @param[in] p_definition Referenced part.
        /// @param[in] p_parameters Continuous rigid placement inputs copied with their graphs.
        Instance(std::string p_name, InstanceDefinition p_definition, const InstanceParameters &p_parameters);

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override;

        /// Copies the reference node coordinates and preserves their autograd graph.
        ///
        /// @return Independent graph-connected placed reference coordinates [node,3].
        torch::Tensor get_nodes() const
        {
            return this->_get_runtime().m_nodes.clone();
        }

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_assembler Calculation runtime resolving geometry, named targets and global indices.
        void update(const Assembler &p_assembler) override;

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
        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Force entries and an optional consistent COO tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };
}  // namespace torchfea
