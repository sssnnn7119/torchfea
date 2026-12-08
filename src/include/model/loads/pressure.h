#pragma once

#include "model/loads/continuous_load.h"
#include "model/elements/dimension3/surfaces/base_surface.h"

namespace torchfea
{
    /// Follower pressure on the named faces of an instance.
    class Pressure : public ContinuousLoad
    {
    public:
        /// Creates a uniform pressure load on a named surface set.
        ///
        /// @param[in] p_instance_name Name of the loaded instance.
        /// @param[in] p_surface_set Key of the surface set on its part.
        /// @param[in] p_pressure Pressure in force per unit deformed area.
        Pressure(std::string p_instance_name, std::string p_surface_set, double p_pressure);

        /// Returns the Python class name for registration.
        ///
        /// @return Class name with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "Pressure";
        }
        /// Reads pressure magnitude.
        ///
        /// @return View of the stored pressure magnitude.
        torch::Tensor pressure() const;
        /// Updates pressure magnitude.
        ///
        /// @param[in] p_value New pressure magnitude.
        void pressure(double p_value);

        /// Resolves model references and prepares global coordinate indices.
        ///
        /// @param[in] p_assembly Parent assembly with the full coordinate layout.
        void initialize(Assembly &p_assembly) override;
        /// Marks the components used by this load.
        ///
        /// @param[in,out] p_RGC_remain_index Per-object Boolean masks in full coordinate order.
        /// @return The same masks with the required components enabled.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Detaches tensors retained by this load after differentiation.
        ///
        /// @param[in,out] p_graph Traversal tracking shared model objects.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Key of the loaded face set.
        std::string m_surface_set;
        /// Name of the loaded instance.
        std::string m_instance_name;
        /// Surface blocks in the order supplied by the part.
        std::vector<std::shared_ptr<BaseSurface>> m_surface_element;

    private:
        /// Global displacement indices [face, xyz, local node].
        torch::Tensor m_Vdot_indices;
        /// Global COO indices [2, nnz] of the pressure tangent.
        torch::Tensor m_Vdot_2_indices;
        /// Index of the instance displacement block.
        int64_t m_load_index = -1;

        /// Evaluates the global force entries and their displacement derivative.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @param[in] p_if_onlyforce Omit the tangent when true.
        /// @return Force indices and values, followed by tangent COO indices and values when requested.
        std::vector<torch::Tensor> _get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                  bool p_if_onlyforce = false) const override;
        /// Evaluates the external potential contributed by this load.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order.
        /// @return Scalar potential in the assembly energy convention.
        torch::Tensor _get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const override;
    };
} // namespace torchfea
