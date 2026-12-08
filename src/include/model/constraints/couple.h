#pragma once

#include "model/constraints/base.h"

namespace torchfea
{
    /// Rigidly couples nodes of an instance to a reference point.
    class Couple : public BaseConstraint
    {
      public:
        /// Constructs the Couple from the supplied model data.
        ///
        /// @param[in] p_instance_name Name of the instance containing the selected geometry.
        /// @param[in] p_set_nodes_name Name of the node set in the instance's part.
        /// @param[in] p_rp_name Name of the reference point in the assembly.
        Couple(std::string p_instance_name, std::string p_set_nodes_name, std::string p_rp_name);
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Couple";
        }
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Applies this object's kinematic prescription to the full coordinate blocks.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return The supplied full coordinate blocks with dependent coordinates rebuilt.
        std::vector<torch::Tensor> &modify_RGC(std::vector<torch::Tensor> &p_RGC) const override;
        /// Computes the additive force and tangent terms for coordinate reduction.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_R0 Full residual before this reduction step, indexed by global coordinate
        ///     number.
        /// @param[in] p_K_indices Zero-based COO row and column indices [2, nnz] of the tangent.
        /// @param[in] p_K_values Tangent entries [nnz] in the order of the COO indices.
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Residual correction R; with the tangent, also K_indices [2, nnz] and K_values [nnz].
        std::vector<torch::Tensor> modify_R_K(const std::vector<torch::Tensor> &p_RGC,
                                              const torch::Tensor &p_R0,
                                              const torch::Tensor &p_K_indices = {},
                                              const torch::Tensor &p_K_values = {},
                                              bool p_if_onlyforce = false) const override;
        /// Lists global coordinates read during constraint reconstruction.
        ///
        /// @return Zero-based global input coordinate indices as a CPU int64 vector.
        torch::Tensor get_input_dofs() const override;
        /// Lists global coordinates written during constraint reconstruction.
        ///
        /// @return Zero-based global dependent coordinate indices as a CPU int64 vector.
        torch::Tensor get_output_dofs() const override;
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Name of the instance containing the selected geometry.
        std::string m_instance_name;
        /// Name of the node set in the instance's part.
        std::string m_set_nodes_name;
        /// Name of the reference point in the assembly.
        std::string m_rp_name;

      private:
        /// Cached map from instance node rows to rows in the coupled set; -1 denotes an uncoupled node.
        mutable torch::Tensor m_node_lookup;
        /// Undeformed global offsets [n, 3] from the reference point to the coupled nodes.
        torch::Tensor m_ref_location;
        /// Index of the nodal coordinate block rebuilt by the coupling.
        int64_t m_couple_index = -1;
        /// Index of the reference point's six-coordinate block.
        int64_t m_rp_index = -1;
        /// Index of the instance displacement block.
        int64_t m_instance_RGC_index = -1;
        /// Sorted zero-based node rows coupled to the reference point.
        torch::Tensor m_indexNodes;
        /// Differentiates the rotated nodal offsets with respect to reference rotation.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return First derivatives [node, xyz, rotation] and second derivatives [node, xyz, rotation,
        ///     rotation].
        std::pair<torch::Tensor, torch::Tensor> _calculate_Ydotz(
            const std::vector<torch::Tensor> &p_RGC) const;
    };
} // namespace torchfea
