#pragma once

#include "interfaces.h"
#include "model/elements/dimension3/element_3d.h"
#include "model/surfaces.h"

#include <map>
#include <mutex>

namespace torchfea
{
    /// Non-cyclic surface reference to the part whose nodes define its tensor options.
    class SurfacePartReference
    {
      public:
        explicit SurfacePartReference(const Part &p_part);
        /// Returns the live node field, including node replacements made after initialization.
        torch::Tensor nodes() const;

      private:
        friend class Part;
        mutable std::mutex m_mutex;
        const Part *m_part;
        torch::Tensor m_retained_nodes;
    };

    class Part : public Serializable
    {
      public:
        /// Constructs a part with its original node tensor.
        explicit Part(torch::Tensor p_nodes);
        Part(const Part &) = delete;
        Part &operator=(const Part &) = delete;
        ~Part() override;

        /// Initializes the element blocks, then the named surfaces.
        void initialize();
        /// Adds or replaces one named block and returns its name.
        std::string add_element(std::shared_ptr<BaseElement> p_element,
                                std::optional<std::string> p_name = {});
        /// Removes a block by name.
        void delete_element(const std::string &p_name);
        /// Records a named node set.
        std::string add_node_set(const std::string &p_name, torch::Tensor p_node_indices);
        /// Removes a named node set.
        void delete_node_set(const std::string &p_name);
        /// Records a named index set and returns its name.
        std::string add_element_set(const std::string &p_name, const torch::Tensor &p_element_indices);
        /// Removes a named index set.
        void delete_element_set(const std::string &p_name);
        /// Adds a named surface set.
        std::string add_surface_set(const std::string &p_name, SurfaceSet p_elements);
        /// Removes a named surface set.
        void delete_surface_set(const std::string &p_name);
        /// Refines redundant generalized coordinates across all element blocks.
        torch::Tensor refine_RGC(const torch::Tensor &p_RGC) const;
        /// Extracts and merges faces selected by a named surface set.
        SurfaceList extract_surfaces(const std::string &p_name) const;
        /// Sums block energies in insertion order.
        torch::Tensor potential_energy(const torch::Tensor &p_RGC,
                                       const torch::Tensor &p_rotation_matrix = {}) const;
        /// Concatenates block force and stiffness indices and values.
        std::array<torch::Tensor, 4> structural_stiffness(const torch::Tensor &p_RGC,
                                                          const torch::Tensor &p_rotation_matrix = {}) const;
        /// Concatenates block force indices and values.
        std::array<torch::Tensor, 2> structural_force(const torch::Tensor &p_RGC,
                                                      const torch::Tensor &p_rotation_matrix = {}) const;

        torch::Tensor m_nodes;
        torch::OrderedDict<std::string, std::shared_ptr<BaseElement>> m_elems;
        torch::OrderedDict<std::string, torch::Tensor> m_set_nodes;
        torch::OrderedDict<std::string, torch::Tensor> m_set_elements;
        Surfaces m_surfaces;
        std::string m_exterior_surface = "extern";
        std::map<std::pair<int64_t, int64_t>, int64_t> m_mid_pt_idxmap;
        torch::Tensor m_mid_pt_idxmap_torch;

      private:
        friend class BaseSurface;
        std::shared_ptr<SurfacePartReference> m_surface_reference;
    };
} // namespace torchfea
