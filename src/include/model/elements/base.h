#pragma once

#include "model/elements/material_contributions.h"

#include <torch/ordered_dict.h>

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

namespace torchfea
{
    /// Class attributes shared by blocks of the same Python element type.
    struct ElementClassData
    {
        std::shared_mutex m_mutex;
        std::vector<torch::Tensor> m_shape_function;
        int64_t m_num_gaussian;
        int64_t m_num_nodes_per_elem;
        torch::Tensor m_gaussian_weight_ref;
        torch::Tensor m_gaussian_coordinates;
        int64_t m_num_surfaces;
        at::ArrayRef<at::IntArrayRef> m_surfaceid_map;
    };

    class BaseElement : public Serializable
    {
      public:
        using MaterialMap = torch::OrderedDict<std::string, std::shared_ptr<Materials_Base>>;

        /// Returns the assigned density tensor with its autograd history.
        torch::Tensor density() const;
        /// Stores the supplied density tensor.
        void density(torch::Tensor p_value);

        /// Assigns a material to the block or to local element indices.
        void set_materials(std::shared_ptr<Materials_Base> p_mat, std::optional<std::string> p_name = {},
                           const torch::Tensor &p_element_indices = {});
        /// Replaces all named materials in insertion order.
        void set_materials(const MaterialMap &p_mat, std::optional<std::string> p_name = {},
                           const torch::Tensor &p_element_indices = {});
        /// Deletes one named material, or all materials when the name is omitted.
        void delete_material(std::optional<std::string> p_name = {});

        /// Initializes element geometry from the current nodes.
        virtual void initialize(const torch::Tensor &p_nodes);
        /// Returns physical Gaussian coordinates.
        virtual torch::Tensor get_gaussian_points(const torch::Tensor &p_nodes) const = 0;
        /// Integrates stored energy over the block.
        virtual torch::Tensor potential_Energy(const torch::Tensor &p_RGC,
                                               const torch::Tensor &p_rotation_matrix = {}) const = 0;
        /// Returns force index/value tensors followed by optional stiffness index/value tensors.
        virtual std::vector<torch::Tensor> structural_Force(const torch::Tensor &p_RGC,
                                                            const torch::Tensor &p_rotation_matrix = {},
                                                            bool p_if_onlyforce = false) const = 0;
        /// Marks the required nodal degrees of freedom.
        virtual torch::Tensor set_required_DoFs(torch::Tensor p_RGC_remain_index) const = 0;
        /// Returns the supplied redundant generalized coordinates.
        virtual torch::Tensor refine_RGC(const torch::Tensor &p_RGC, const torch::Tensor &p_nodes) const;

        MaterialMap m_materials;
        torch::OrderedDict<std::string, torch::Tensor> m_material_element_indices;
        std::vector<torch::Tensor> m_shape_function_gaussian;
        torch::Tensor m_gaussian_weight;

      protected:
        /// Initializes connectivity and converts the shared reference tensors to the active tensor options.
        BaseElement(torch::Tensor p_elems_index, torch::Tensor p_elems, ElementClassData &p_cls);

        /// Iterates the materials in their original assignment order.
        auto _iter_material_values() const
        {
            return this->m_materials |
                   std::views::transform([](const auto &p_item) { return p_item.value(); });
        }

        /// Yields materials and their optional local indices in assignment order.
        MaterialContributions _iter_material_contributions() const;

        ElementClassData &m_cls;
        torch::Tensor m_elems_index;
        torch::Tensor m_elems;

      private:
        torch::Tensor m_density;
    };
} // namespace torchfea
