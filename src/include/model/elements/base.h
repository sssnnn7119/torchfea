#pragma once

#include "model/elements/material_contributions.h"

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

namespace torchfea
{
    /// Class attributes shared by blocks of the same Python element type.
    struct ElementClassData
    {
        /// Protects shared reference data during initialization.
        std::shared_mutex m_mutex;
        /// Shape polynomial coefficients and their reference derivatives.
        std::vector<torch::Tensor> m_shape_function;
        /// Number of quadrature points per element.
        int64_t m_num_gaussian;
        /// Number of nodes in one element.
        int64_t m_num_nodes_per_elem;
        /// Integration weights on the reference element.
        torch::Tensor m_gaussian_weight_ref;
        /// Quadrature locations in the reference element.
        torch::Tensor m_gaussian_coordinates;
        /// Number of faces per volume element.
        int64_t m_num_surfaces;
        /// Zero-based local node numbers for each face, in face order.
        at::ArrayRef<at::IntArrayRef> m_surfaceid_map;
    };

    /// Element connectivity, shared reference data and per-block material assignments.
    class BaseElement : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "BaseElement");


        /// Returns the assigned density tensor with its autograd history.
        ///
        /// @return Stored density tensor sharing its original storage and autograd history.
        torch::Tensor get_density() const;
        /// Stores the supplied density tensor.
        ///
        /// @param[in] p_value Assigned mass density tensor.
        void set_density(torch::Tensor p_value);
        /// Copies the element labels in connectivity-row order.
        ///
        /// @return Independent integer Tensor [element], retaining its original dtype and device.
        torch::Tensor get_element_labels() const;
        /// Copies the zero-based node rows of each element.
        ///
        /// @return Independent integer Tensor [element, local_node]; edits do not change topology.
        torch::Tensor get_connectivity() const;
        /// Copies the integration weights of the initialized reference geometry.
        ///
        /// @return Tensor [quadrature_point, element], retaining geometry autograd history.
        /// @throws std::logic_error If the element has not been initialized.
        torch::Tensor get_gaussian_weights() const;

        /// Assigns a material to the block or to local element indices.
        ///
        /// @param[in] p_mat Material assignment for this element block.
        /// @param[in] p_name Optional registry key for a single assignment.
        /// @param[in] p_element_indices Indices of the selected elements.
        void set_materials(std::shared_ptr<MaterialsBase> p_mat, std::optional<std::string> p_name = {},
                           const torch::Tensor &p_element_indices = {});
        /// Replaces all named materials in the input map's key order.
        ///
        /// @param[in] p_mat Complete ordered registry of named materials.
        /// @param[in] p_name Optional registry key for a single assignment.
        /// @param[in] p_element_indices Must be undefined when replacing the entire registry.
        void set_materials(const std::map<std::string, std::shared_ptr<MaterialsBase>> &p_mat,
                           std::optional<std::string> p_name = {},
                           const torch::Tensor &p_element_indices = {});
        /// Deletes one named material, or all materials when the name is omitted.
        ///
        /// @param[in] p_name Material key. Omission clears all assignments.
        void delete_material(std::optional<std::string> p_name = {});

        /// Initializes element geometry from the current nodes.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        virtual void initialize(const torch::Tensor &p_nodes);
        /// Returns physical Gaussian coordinates.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        /// @return Interpolated Cartesian positions at integration points.
        virtual torch::Tensor get_gaussian_points(const torch::Tensor &p_nodes) const = 0;
        /// Integrates stored energy over the block.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @return Total stored strain energy of the element block.
        virtual torch::Tensor potential_Energy(const torch::Tensor &p_RGC,
                                               const torch::Tensor &p_rotation_matrix = {}) const = 0;
        /// Returns force index/value tensors followed by optional stiffness index/value tensors.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @param[in] p_if_onlyforce When true, omit the tangent stiffness entries.
        /// @return Force indices and values, followed by COO stiffness indices and values when
        ///     requested.
        virtual std::vector<torch::Tensor> structural_Force(const torch::Tensor &p_RGC,
                                                            const torch::Tensor &p_rotation_matrix = {},
                                                            bool p_if_onlyforce = false) const = 0;
        /// Marks the required nodal degrees of freedom.
        ///
        /// @param[in,out] p_RGC_remain_index Boolean mask of nodal degrees of freedom to retain.
        /// @return The supplied mask after marking the degrees of freedom used by this block.
        virtual torch::Tensor set_required_DoFs(torch::Tensor p_RGC_remain_index) const = 0;
        /// Returns the supplied redundant generalized coordinates.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        /// @return Nodal displacement coordinates after element-specific refinement.
        virtual torch::Tensor refine_RGC(const torch::Tensor &p_RGC, const torch::Tensor &p_nodes) const;

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Materials keyed by assignment name.
        std::map<std::string, std::shared_ptr<MaterialsBase>> m_materials;
        /// Named material selections of local element rows.
        std::map<std::string, torch::Tensor> m_material_element_indices;
        /// Shape function values and derivatives evaluated at quadrature points.
        std::vector<torch::Tensor> m_shape_function_gaussian;
        /// Quadrature weights used for integration.
        torch::Tensor m_gaussian_weight;

      protected:
        friend class BodyForce;
        friend class Part;
        friend class Serializable;
        friend class ControllerToInp;
        /// Initializes connectivity and converts the shared reference tensors to the active tensor options.
        ///
        /// @param[in] p_elems_index Element tags in connectivity row order.
        /// @param[in] p_elems Zero-based node indices [element, local node].
        /// @param[in,out] p_cls Reference data shared by blocks of this concrete element type.
        BaseElement(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls);

        /// Iterates the materials in their original assignment order.
        ///
        /// @return Shared material handles in assignment order.
        std::vector<std::shared_ptr<MaterialsBase>> _iter_material_values() const;

        /// Yields materials and their optional local indices in assignment order.
        ///
        /// @return Single-pass range of material handles and optional local element indices.
        MaterialContributions _iter_material_contributions() const;

        /// Reference data shared by blocks of this concrete element type.
        ElementClassData &m_cls;
        /// Element tags in connectivity row order.
        torch::Tensor m_elems_index;
        /// Zero-based node indices [element, local node].
        torch::Tensor m_elems;

      private:
        /// Assigned mass density tensor.
        torch::Tensor m_density;
        /// Material registration order for stress, tangent and energy accumulation.
        std::vector<std::string> m_material_order;
    };
} // namespace torchfea
