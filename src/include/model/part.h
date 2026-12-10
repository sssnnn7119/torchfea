#pragma once

#include "interfaces.h"
#include "model/elements/dimension3/element_3d.h"
#include "model/surfaces.h"

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Non-cyclic surface reference to the part whose nodes define its tensor options.
    class SurfacePartReference
    {
      public:
        /// Binds surface coordinate lookups to the lifetime of the supplied part.
        ///
        /// @param[in] p_part Part supplying the reference node coordinates.
        explicit SurfacePartReference(const Part &p_part);
        /// Returns the live node field, including node replacements made after initialization.
        ///
        /// @return Current nodal coordinate tensor sharing the retained storage.
        torch::Tensor get_nodes() const;

      private:
        friend class Part;
        /// Serializes access to live and retained nodal coordinates.
        mutable std::mutex m_mutex;
        /// Reference to the part providing live nodal coordinates.
        const Part *m_part;
        /// Last available nodal coordinates after part destruction.
        torch::Tensor m_retained_nodes;
    };

    /// Reference mesh owning nodal coordinates, element blocks and named selections.
    class Part : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "Part");

        /// Constructs a part with its original node tensor.
        ///
        /// @param[in] p_nodes Nodal coordinates [node, xyz].
        explicit Part(torch::Tensor p_nodes);
        Part(const Part &) = delete;
        Part &operator=(const Part &) = delete;
        /// Retains the last node coordinates for surfaces that outlive this part.
        ~Part() override;

        /// Lists the element blocks in the order used for integration and assembly.
        ///
        /// @return Element names in registration order.
        std::vector<std::string> get_element_names() const;
        /// Lists node sets in registration order.
        ///
        /// @return Independent copy of the registered node-set names.
        std::vector<std::string> get_node_set_names() const;
        /// Lists element sets in registration order.
        ///
        /// @return Independent copy of the registered element-set names.
        std::vector<std::string> get_element_set_names() const;
        /// Lists surface sets in registration order.
        ///
        /// @return Independent copy of the registered surface-set names.
        std::vector<std::string> get_surface_set_names() const;
        /// Returns the registry key used for the exterior surface.
        ///
        /// @return Current exterior-surface key, which may be empty.
        const std::string &get_exterior_surface() const;
        /// Selects the exterior-surface key without changing the named selections.
        ///
        /// @param[in] p_name Key to store; leading and trailing whitespace is removed.
        void set_exterior_surface(const std::string &p_name);

        /// Initializes the element blocks, then the named surfaces.
        void initialize();
        /// Adds or replaces one named block and returns its name.
        ///
        /// @param[in] p_element Shared element block to register.
        /// @param[in] p_name Optional registry key for a single assignment.
        /// @return Registry key for the added selection or block.
        std::string add_element(std::shared_ptr<BaseElement> p_element,
                                std::optional<std::string> p_name = {});
        /// Removes a block by name.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        void delete_element(const std::string &p_name);
        /// Combines blocks of the same concrete type in the supplied order.
        ///
        /// @param[in] p_element_name_list Names of existing blocks to merge.
        /// @param[in] p_element_name_new Name of the resulting block.
        void merge_elements(const std::vector<std::string> &p_element_name_list,
                            const std::string &p_element_name_new);
        /// Replaces selected linear solids with quadratic blocks sharing edge midpoint nodes.
        ///
        /// @param[in] p_element_name_list Names of the source linear blocks.
        /// @param[in] p_new_element_name_list Replacement names in corresponding order.
        /// @param[in] p_if_update_setnodes Include a midpoint in sets containing both endpoints.
        void convert_linear_to_quadratic_elements(const std::vector<std::string> &p_element_name_list,
                                                  const std::vector<std::string> &p_new_element_name_list,
                                                  bool p_if_update_setnodes = true);

        /// Records a named node set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @param[in] p_node_indices Zero-based node rows in the part.
        /// @return Registry key for the added selection or block.
        std::string add_node_set(const std::string &p_name, torch::Tensor p_node_indices);
        /// Removes a named node set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        void delete_node_set(const std::string &p_name);
        /// Records a named index set and returns its name.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @param[in] p_element_indices Indices of the selected elements.
        /// @return Registry key for the added selection or block.
        std::string add_element_set(const std::string &p_name, const torch::Tensor &p_element_indices);
        /// Removes a named index set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        void delete_element_set(const std::string &p_name);
        /// Adds a named surface set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @param[in] p_elements Element selections paired with local face numbers.
        /// @return Registry key for the added selection or block.
        std::string add_surface_set(const std::string &p_name,
                                    std::vector<std::pair<torch::Tensor, int64_t>> p_elements);
        /// Handles the Python surface-set deletion request.
        ///
        /// @throws std::invalid_argument For the protected exterior set.
        /// @throws std::out_of_range For an unknown set.
        /// @throws std::logic_error For an existing named set, which has no deletion operation.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        void delete_surface_set(const std::string &p_name);
        /// Refines redundant generalized coordinates across all element blocks.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @return Nodal displacement coordinates after element-specific refinement.
        torch::Tensor refine_RGC(const torch::Tensor &p_RGC) const;
        /// Extracts and merges faces selected by a named surface set.
        ///
        /// @param[in] p_name Name of the requested registry entry.
        /// @return Merged surface blocks for the named selection.
        std::vector<std::shared_ptr<BaseSurface>> extract_surfaces(const std::string &p_name) const;
        /// Writes nodes, element blocks, sets and surfaces as an Abaqus part.
        ///
        /// @param[in] p_file_path Destination INP file.
        /// @param[in] p_part_name Abaqus part name in the output header.
        void export_inp(const std::filesystem::path &p_file_path, const std::string &p_part_name = "Part-1") const;

        /// Sums block energies in insertion order.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @return Sum of the element blocks' stored strain energies.
        torch::Tensor potential_energy(const torch::Tensor &p_RGC,
                                       const torch::Tensor &p_rotation_matrix = {}) const;
        /// Concatenates block force and stiffness indices and values.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @return Force indices, force values, COO stiffness indices and stiffness values.
        std::array<torch::Tensor, 4> structural_stiffness(const torch::Tensor &p_RGC,
                                                          const torch::Tensor &p_rotation_matrix = {}) const;
        /// Concatenates block force indices and values.
        ///
        /// @param[in] p_RGC Instance nodal displacement coordinates, with xyz components in the last
        ///     dimension.
        /// @param[in] p_rotation_matrix Optional [3, 3] rotation of the instance frame.
        /// @return Force indices and corresponding force values.
        std::array<torch::Tensor, 2> structural_force(const torch::Tensor &p_RGC,
                                                      const torch::Tensor &p_rotation_matrix = {}) const;

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Nodal coordinates [node, xyz].
        torch::Tensor m_nodes;
        /// Element blocks indexed by name.
        std::map<std::string, std::shared_ptr<BaseElement>> m_elems;
        /// Named node selections.
        std::map<std::string, torch::Tensor> m_set_nodes;
        /// Named element selections.
        std::map<std::string, torch::Tensor> m_set_elements;
        /// Named surface selections and their initialized face blocks.
        Surfaces m_surfaces;
        /// Registry key of the exterior surface.
        std::string m_exterior_surface = "extern";
        /// Mapping from edge endpoint rows to the corresponding midpoint row.
        std::map<std::pair<int64_t, int64_t>, int64_t> m_mid_pt_idxmap;
        /// Tensor representation of the midpoint lookup.
        torch::Tensor m_mid_pt_idxmap_torch;

      private:
        friend class BaseSurface;
        friend class Serializable;
        /// Registration order used to concatenate block forces and stiffness entries.
        std::vector<std::string> m_element_order;
        /// Registration order of node sets in Abaqus output.
        std::vector<std::string> m_node_set_order;
        /// Registration order of element sets in Abaqus output.
        std::vector<std::string> m_element_set_order;
        /// Lifetime-managed node access shared by this part's surface elements.
        std::shared_ptr<SurfacePartReference> m_surface_reference;

        /// Returns local endpoint pairs in quadratic connectivity order.
        ///
        /// @param[in] p_element_type Python linear element class name.
        /// @return Local edge indices for this element type.
        static std::span<const std::array<int64_t, 2>> _get_linear_edges_for_element_type(
            const std::string &p_element_type);
        /// Appends edge midpoint columns to linear connectivity.
        ///
        /// @param[in] p_element_type Python linear element class name.
        /// @param[in] p_elems Original connectivity [element, local node].
        /// @param[in] p_edge_to_mid_index Directed global edge to midpoint node mapping.
        /// @return Quadratic connectivity on the input device.
        static torch::Tensor _build_quadratic_connectivity(
            const std::string &p_element_type, const torch::Tensor &p_elems,
            const std::map<std::pair<int64_t, int64_t>, int64_t> &p_edge_to_mid_index);
    };
} // namespace torchfea
