#pragma once

#include "model/loads/continuous_load.h"

namespace torchfea
{
    /// Adds a penalty force that drives one local coordinate toward a prescribed value.
    class Penalty_DoF : public ContinuousLoad
    {
      public:
        /// Constructs the Penalty_DoF from the supplied model data.
        ///
        /// @param[in] p_obj_name Name of the object whose local coordinate is selected.
        /// @param[in] p_s Zero-based flattened coordinate index within the selected object.
        /// @param[in] p_target Prescribed value of the selected coordinate.
        /// @param[in] p_k Scalar penalty stiffness.
        /// @param[in] p_obj_type Registry to search, or auto to require a unique match across
        ///     registries.
        Penalty_DoF(std::string p_obj_name, int64_t p_s, double p_target, double p_k,
                    std::string p_obj_type = "auto");
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Penalty_DoF";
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
        /// Accesses the stiffness of the penalty force.
        ///
        /// @return Scalar penalty stiffness.
        torch::Tensor k() const;
        /// Accesses the stiffness of the penalty force.
        ///
        /// @param[in] p_value Scalar penalty stiffness.
        void k(const torch::Tensor &p_value);
        /// Accesses the prescribed local coordinate.
        ///
        /// @return Prescribed value of the selected coordinate.
        torch::Tensor target() const;
        /// Accesses the prescribed local coordinate.
        ///
        /// @param[in] p_value Prescribed value of the selected coordinate.
        void target(const torch::Tensor &p_value);
        /// Name of the object whose local coordinate is selected.
        std::string m_obj_name;
        /// Zero-based flattened coordinate index within the selected object.
        int64_t m_s;
        /// Registry to search, or auto to require a unique match across registries.
        std::string m_obj_type;

      private:
        /// Index of the selected object's full coordinate block.
        int64_t m_rgc_list_index = -1;
        /// Zero-based flattened index within that block.
        int64_t m_rgc_local_flat_index = -1;
        /// Global coordinate number after adding the object's block offset.
        int64_t m_global_s = -1;
        /// Resolves an object's flattened local coordinate into assembly indices.
        ///
        /// @return Block index rgc_idx, local offset s, and global coordinate global_s.
        std::array<int64_t, 3> _locate_object_local_s() const;
        /// Casts stiffness and target to match the current coordinate.
        ///
        /// @param[in] p_ref Tensor supplying the destination dtype and device.
        /// @return Penalty stiffness k and prescribed coordinate target.
        std::pair<torch::Tensor, torch::Tensor> _get_params_like(const torch::Tensor &p_ref) const;
        /// Selects the active local coordinate.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar coordinate sharing storage with the selected block.
        torch::Tensor _get_s_now(const std::vector<torch::Tensor> &p_RGC) const;
        /// Evaluates this load's unscaled force and tangent in global coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Force indices and force values, followed by COO stiffness indices and values when
        ///     requested.
        std::vector<torch::Tensor> _get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                  bool p_if_onlyforce = false) const override;
        /// Evaluates the unscaled external potential of this load.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar external potential.
        torch::Tensor _get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const override;
    };
} // namespace torchfea
