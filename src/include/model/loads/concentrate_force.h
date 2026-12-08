#pragma once

#include "model/loads/continuous_load.h"

namespace torchfea
{
    /// Applies a three-component global force to a reference point.
    class Concentrate_Force : public ContinuousLoad
    {
      public:
        /// Constructs the Concentrate_Force from the supplied model data.
        ///
        /// @param[in] p_rp_name Name of the reference point in the assembly.
        /// @param[in] p_force Three global Cartesian force components.
        Concentrate_Force(std::string p_rp_name, const std::vector<double> &p_force);
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Concentrate_Force";
        }
        /// Accesses the global reference-point force.
        ///
        /// @return Three global Cartesian force components.
        torch::Tensor force() const;
        /// Accesses the global reference-point force.
        ///
        /// @param[in] p_value Three global Cartesian force components.
        void force(const torch::Tensor &p_value);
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
        /// Name of the reference point in the assembly.
        std::string m_rp_name;
        /// Index of the reference point's six-coordinate block.
        int64_t m_rp_index = -1;

      private:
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
