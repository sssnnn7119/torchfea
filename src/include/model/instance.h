#pragma once

#include "model/obj_base.h"
#include "model/part.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Places a shared part in the assembly and offsets its local degrees of freedom.
    class Instance : public BaseObj
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(BaseObj::m_archive_name, "Instance");

        /// Constructs the Instance from the supplied model data.
        ///
        /// @param[in] p_part_name Name of the shared part referenced by the instance.
        /// @param[in] p_translation Global translation [3]. When omitted, the translation is zero.
        /// @param[in] p_rotation Rotation vector [3] in radians. When omitted, the rotation is zero.
        explicit Instance(std::string p_part_name, const torch::Tensor &p_translation = {},
                          const torch::Tensor &p_rotation = {});
        /// Accesses the name of the part's exterior surface.
        ///
        /// @return Name of the linked part's exterior surface.
        const std::string &get_exterior_surface() const;
        /// Accesses the name of the part's exterior surface.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        void set_exterior_surface(const std::string &p_name);
        /// Accesses the element blocks of the shared part.
        ///
        /// @return The part's element registry, borrowed from the shared part.
        const std::map<std::string, std::shared_ptr<BaseElement>> &get_elements() const;
        /// Evaluates the translated and rotated nodal coordinates.
        ///
        /// @return Global nodal positions [n, 3] in the instance frame transformed to assembly
        ///     coordinates.
        torch::Tensor get_nodes() const;
        /// Copies the instance placement translation.
        ///
        /// @return Independent Tensor [3], retaining its dtype, device and autograd history.
        torch::Tensor get_translation() const;
        /// Copies the instance placement rotation vector.
        ///
        /// @return Independent Tensor [3], in radians, retaining its dtype, device and graph.
        torch::Tensor get_rotation() const;
        /// Copies the placement rotation matrix, including the identity placement.
        ///
        /// @return Independent Tensor [3, 3] mapping local vectors to global vectors.
        torch::Tensor get_rotation_matrix() const;
        /// Accesses the named surfaces of the shared part.
        ///
        /// @return The surface sets of the linked part.
        const Surfaces &get_surfaces() const;
        /// Accesses the node sets of the shared part.
        ///
        /// @return The part's node-set registry with zero-based local node indices.
        const std::map<std::string, torch::Tensor> &get_node_sets() const;
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const override;
        /// Applies part-level coordinate refinement in instance order.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Full coordinate blocks after refinement.
        std::vector<torch::Tensor> &refine_RGC(std::vector<torch::Tensor> &p_RGC) const;
        /// Integrates the part energy at the instance displacement.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return Scalar strain energy.
        torch::Tensor potential_energy(const std::vector<torch::Tensor> &p_RGC) const;
        /// Offsets the part response into global assembly coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @param[in] p_if_onlyforce Return only the force response when true; otherwise include the
        ///     tangent.
        /// @return Force indices and force values, followed by COO stiffness indices and values when
        ///     requested.
        std::vector<torch::Tensor> structural_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                        bool p_if_onlyforce = false) const;
        /// Resolves a named surface set into element groups.
        ///
        /// @param[in] p_name Registry key identifying the selected object.
        /// @return Surface element groups in the named selection.
        std::vector<std::shared_ptr<BaseSurface>> extract_surfaces(const std::string &p_name) const;
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Name of the shared part referenced by the instance.
        std::string m_part_name;
        /// Shared part containing the reference mesh and element blocks.
        std::shared_ptr<Part> m_part;
        /// Active rotation matrix [3, 3], undefined for the identity placement.
        torch::Tensor m_rotation_matrix;

      private:
        friend class ControllerToInp;
        friend class Serializable;
        /// Global translation [3]. When omitted, the translation is zero.
        torch::Tensor m_translation;
        /// Rotation vector [3] in radians. When omitted, the rotation is zero.
        torch::Tensor m_rotation;
        /// Applies a rotation vector to rows of Cartesian vectors.
        ///
        /// @param[in] p_vector0 Input vectors with three Cartesian components per row.
        /// @param[in] p_rotation_vector Rotation vector [3] in radians. An undefined tensor leaves
        ///     vectors unchanged.
        /// @return Rotated Cartesian vectors [n, 3].
        static torch::Tensor _transform(torch::Tensor p_vector0, const torch::Tensor &p_rotation_vector = {});
    };
} // namespace torchfea
