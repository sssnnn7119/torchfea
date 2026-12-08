#pragma once

#include "model/boundarys/base.h"

namespace torchfea
{
    /// Prescribes zero displacement on selected components of a named node set.
    class Boundary_Condition : public BaseBoundary
    {
      public:
        /// Constructs the Boundary_Condition from the supplied model data.
        ///
        /// @param[in] p_instance_name Name of the instance containing the selected geometry.
        /// @param[in] p_set_nodes_name Name of the node set in the instance's part.
        /// @param[in] p_indexDoF Zero-based local component indices to prescribe.
        Boundary_Condition(std::string p_instance_name, std::string p_set_nodes_name,
                           std::vector<int64_t> p_indexDoF = {0, 1, 2});
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Boundary_Condition";
        }
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Applies this object's kinematic prescription to the full coordinate blocks.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return The supplied full coordinate blocks with dependent coordinates rebuilt.
        std::vector<torch::Tensor> &modify_RGC(std::vector<torch::Tensor> &p_RGC) const override;
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Name of the node set in the instance's part.
        std::string m_set_nodes_name;
        /// Name of the instance containing the selected geometry.
        std::string m_instance_name;
        /// Zero-based node rows in the selected node set.
        torch::Tensor m_index_nodes;
        /// Zero-based local component indices to prescribe.
        std::vector<int64_t> m_indexDoF;

      private:
        /// Index of the constrained object's full coordinate block.
        int64_t m_constraint_index = -1;
    };
} // namespace torchfea
