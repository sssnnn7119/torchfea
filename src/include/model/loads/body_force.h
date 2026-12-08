#pragma once

#include "model/loads/continuous_load.h"

namespace torchfea
{
    /// Integrates a uniform force per unit reference volume over an element block.
    class BodyForce : public ContinuousLoad
    {
    public:
        /// Constructs the BodyForce from the supplied model data.
        ///
        /// @param[in] p_instance_name Name of the instance containing the selected geometry.
        /// @param[in] p_element_name Name of the element block receiving the distributed load.
        /// @param[in] p_force_density Global force per unit reference volume, in xyz order.
        BodyForce(std::string p_instance_name, std::string p_element_name,
                  const std::vector<double> &p_force_density = {0., 0., -9.81e-6});
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "BodyForce";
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
        /// Accesses the uniform force per unit reference volume.
        ///
        /// @return Global force per unit reference volume, in xyz order.
        torch::Tensor force_density() const;
        /// Accesses the uniform force per unit reference volume.
        ///
        /// @param[in] p_value Global force per unit reference volume, in xyz order.
        void force_density(const torch::Tensor &p_value);
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

    private:
        friend class ControllerToInp;
        friend class Serializable;
        /// Name of the element block receiving the distributed load.
        std::string m_element_name;
        /// Name of the instance containing the selected geometry.
        std::string m_instance_name;
        /// Global translational degree indices [element, node, xyz] for the integrated load.
        torch::Tensor m_pdU_indices;
        /// Flattened integrated force entries matching the global indices.
        torch::Tensor m_pdU_values;
        /// Volume element block to which the load is applied.
        std::shared_ptr<class Element_3D> m_element;
        /// Index of the instance displacement block.
        int64_t m_instance_RGC_index = -1;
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
