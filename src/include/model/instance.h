#pragma once
#include "model/part.h"

namespace torchfea
{
    /// Named placement of one shared mesh.
    struct InstanceDefinition final : ComponentDefinition
    {
        /// @param[in] p_part_name Name in the part registry.
        explicit InstanceDefinition(std::string p_part_name) : m_part_name(std::move(p_part_name))
        {
        }
        std::string m_part_name;  ///< Part referenced by this instance.
    };
    /// Continuous rigid placement parameters.
    struct InstanceParameters final : ComponentParameters
    {
        torch::Tensor m_translation;  ///< Translation [3], undefined for zero.
        torch::Tensor m_rotation;     ///< Rotation vector [3], undefined for identity.
    };
    /// Computes strain energy, internal force and tangent of a placed mesh.
    class Instance final : public TypedComponent<InstanceDefinition, InstanceParameters, EnergyProvider>
    {
    public:
        /// @param[in] p_name Registry key for this instance.
        /// @param[in] p_definition Referenced part.
        /// @param[in] p_parameters Rigid placement.
        Instance(std::string p_name, InstanceDefinition p_definition, InstanceParameters p_parameters);
        void update(const Assembler &p_assembler) override;
        int get_num_rgc_dofs() const override;
        void set_required_DoFs(torch::Tensor &p_mask) const override;
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;
        /// @return Placed reference coordinates [node,3].
        const torch::Tensor &get_nodes() const
        {
            return this->m_runtime.m_nodes;
        }

    private:
        struct Runtime
        {
            torch::Tensor m_nodes;                 ///< Placed reference nodes [n,3].
            std::vector<ElementRuntime> m_blocks;  ///< Geometry and integration indices for each block.
        };
        std::string m_name;  ///< Instance name in the assembly definition.
        Runtime m_runtime;   ///< Caches owned by this assembler.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };
}  // namespace torchfea
