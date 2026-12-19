#pragma once

#include "cad/mesh.h"
#include "cad/operation.h"
#include <filesystem>

namespace torchfea::cad
{
    /// Selection evaluated against the final topology after replay.
    struct CADSetDefinition
    {
        std::string m_kind;     ///< node, surface or element.
        std::string m_selector; ///< cad:all or cad:<entity>:<positive tag>.
        std::string m_name;     ///< Unique name within the selected kind.
    };

    /// Ordered construction of one part from one or more solids.
    class CADHistory
    {
    public:
        double m_mesh_size;                        ///< Target length in model units.
        std::string m_exterior_surface = "extern"; ///< Name for faces incident on one tetrahedron.

        /// @param[in] p_mesh_size Positive target edge length.
        explicit CADHistory(double p_mesh_size = 1.) : m_mesh_size(p_mesh_size) {}

        /// Appends a feature. Booleans and transforms consume their inputs.
        /// @param[in] p_operation Primitive, transformation or Boolean feature.
        /// @param[in] p_name Optional unique identifier.
        /// @return Identifier usable as an input for later operations.
        std::string add_operation(CADOperation p_operation, std::string p_name = {});

        /// @param[in] p_path Source STEP file embedded in the history.
        /// @param[in] p_name Optional operation identifier.
        /// @return Identifier of the imported solid group.
        std::string import_step(const std::filesystem::path &p_path, std::string p_name = {});

        /// @param[in] p_selector Vertex, curve, surface or all nodes.
        /// @param[in] p_name Optional node set name.
        /// @return Assigned name.
        std::string add_node_set(std::string p_selector, std::string p_name = {});
        /// @param[in] p_selector Volume or all elements.
        /// @param[in] p_name Optional element set name.
        /// @return Assigned name.
        std::string add_element_set(std::string p_selector, std::string p_name = {});
        /// @param[in] p_selector Surface or entire exterior.
        /// @param[in] p_name Optional surface name.
        /// @return Assigned name.
        std::string add_surface_set(std::string p_selector, std::string p_name = {});

        /// @return Ordered operations with persistent identifiers.
        const auto &get_operations() const { return this->m_operations; }
        /// @return Topology selections in declaration order.
        const auto &get_sets() const { return this->m_sets; }
        /// @return Surface triangulation with entity tags, without volume meshing.
        TriangleMesh preview() const;
        /// @return Tetrahedra, node sets and local surface groups.
        MeshData mesh_data() const;
        /// @param[in] p_order One or two.
        /// @return One material-free part.
        PartDefinition mesh(uint8_t p_order = 1) const { return this->mesh_data().to_part(p_order); }
        /// @param[in] p_path Destination STEP file.
        void export_step(const std::filesystem::path &p_path) const;
        /// @return Self-contained UTF-8 history document.
        std::string to_json() const;
        /// @param[in] p_document Serialized feature history.
        /// @return Validated feature history.
        static CADHistory from_json(const std::string &p_document);
        /// @param[in] p_path JSON destination.
        void save(const std::filesystem::path &p_path) const;
        /// @param[in] p_path JSON source.
        /// @return Reconstructed feature history.
        static CADHistory load(const std::filesystem::path &p_path);

    private:
        std::vector<CADOperation> m_operations; ///< Ordered feature records.
        std::vector<CADSetDefinition> m_sets;   ///< Selections resolved after meshing.
        std::string _add_set(std::string p_kind, std::string p_selector, std::string p_name);
        void _replay() const;
    };
}
