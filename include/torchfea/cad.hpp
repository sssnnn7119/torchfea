#pragma once

#include "part.hpp"

#include <tuple>

namespace torchfea::api
{
    /// Tetrahedral mesh and its named element sets.
    class MeshData : public detail::Handle<torchfea_handle_mesh_data, torchfea_destroy_MeshData>
    {
    public:
        using Handle::Handle;

        /// Build a part from the generated tetrahedra.
        /// @param[in] p_order One for C3D4, two for runtime promotion to C3D10.
        /// @return An owned PartDefinition handle.
        [[nodiscard]] PartDefinition to_part(std::uint8_t p_order) const
        {
            return PartDefinition(detail::output<torchfea_handle_part_definition *>(torchfea_function_MeshData_to_part,
                                                                                    this->get(), p_order));
        }

        /// Count the named element sets.
        /// @return Number of named C3D4 row sets.
        [[nodiscard]] std::size_t get_element_set_count() const
        {
            return detail::output<std::size_t>(torchfea_function_MeshData_get_element_set_count, this->get());
        }

        /// Read an element set name by index.
        /// @param[in] p_index Zero-based set index.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_element_set_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_MeshData_get_element_set_name, this->get(), p_index));
        }

        /// Look up the element rows in a named set.
        /// @param[in] p_name Set name.
        /// @return Owned zero-based C3D4 rows.
        [[nodiscard]] Tensor get_element_set(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_MeshData_get_element_set,
                                                                   this->get(), p_name.c_str()));
        }
    };

    /// CAD construction document, preview and mesh.
    class CADHistory : public detail::Handle<torchfea_handle_cad_history, torchfea_destroy_CADHistory>
    {
    public:
        using Handle::Handle;

        /// Parses a history without loading Gmsh.
        /// @param[in] p_document Serialized CADHistory JSON.
        explicit CADHistory(const std::string &p_document)
            : Handle(detail::output<torchfea_handle_cad_history *>(torchfea_create_CADHistory, p_document.c_str()))
        {
        }

        /// Read a CAD history from disk.
        /// @param[in] p_path Path to a CAD history JSON file.
        /// @return An owned CADHistory handle.
        [[nodiscard]] static CADHistory load(const std::string &p_path)
        {
            return CADHistory(
                detail::output<torchfea_handle_cad_history *>(torchfea_function_CADHistory_load, p_path.c_str()));
        }

        /// Write the history as JSON.
        /// @param[in] p_path JSON file destination.
        void save(const std::string &p_path) const
        {
            detail::check(torchfea_function_CADHistory_save(this->get(), p_path.c_str()));
        }

        /// Replay the history and export its STEP geometry.
        /// @param[in] p_path STEP destination.
        void export_step(const std::string &p_path) const
        {
            detail::check(torchfea_function_CADHistory_export_step(this->get(), p_path.c_str()));
        }

        /// Triangulate the history for display.
        /// @return nodes, triangles, tags, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor> preview() const
        {
            torchfea_handle_tensor *nodes{};
            torchfea_handle_tensor *triangles{};
            torchfea_handle_tensor *tags{};
            detail::check(torchfea_function_CADHistory_preview(this->get(), &nodes, &triangles, &tags));
            return {Tensor(nodes), Tensor(triangles), Tensor(tags)};
        }

        /// Generate a tetrahedral mesh from the history.
        /// @return An owned MeshData handle.
        [[nodiscard]] MeshData mesh_data() const
        {
            return MeshData(
                detail::output<torchfea_handle_mesh_data *>(torchfea_function_CADHistory_mesh_data, this->get()));
        }
    };

    /// Outer shell and optional cavities for meshing.
    class CADBoundary : public detail::Handle<torchfea_handle_cad_boundary, torchfea_destroy_CADBoundary>
    {
    public:
        using Handle::Handle;

        /// Create an empty collection of closed shells.
        CADBoundary() : Handle(detail::output<torchfea_handle_cad_boundary *>(torchfea_create_CADBoundary)) {}

        /// Set the outer shell from an indexed triangle mesh.
        /// @param[in] p_nodes Floating coordinates [N,3].
        /// @param[in] p_triangles Zero-based integer connectivity [T,3].
        /// @param[in] p_name Optional name for the outer shell, nullptr for surface_0_All.
        void set_exterior(const Tensor &p_nodes, const Tensor &p_triangles, const char *p_name = nullptr)
        {
            detail::check(
                torchfea_function_CADBoundary_set_exterior(this->get(), p_nodes.get(), p_triangles.get(), p_name));
        }

        /// Add a closed cavity to the boundary.
        /// @param[in] p_nodes Floating coordinates [N,3].
        /// @param[in] p_triangles Zero-based integer connectivity [T,3].
        /// @param[in] p_name Optional cavity name, nullptr for automatic naming.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string add_cavity(const Tensor &p_nodes, const Tensor &p_triangles,
                                             const char *p_name = nullptr)
        {
            return detail::text(detail::output<const char *>(torchfea_function_CADBoundary_add_cavity, this->get(),
                                                             p_nodes.get(), p_triangles.get(), p_name));
        }

        /// Mesh the volume between the outer shell and its cavities.
        /// @param[in] p_mesh_size Target edge length.
        /// @return An owned MeshData handle.
        [[nodiscard]] MeshData mesh_data(double p_mesh_size) const
        {
            return MeshData(detail::output<torchfea_handle_mesh_data *>(torchfea_function_CADBoundary_mesh_data,
                                                                        this->get(), p_mesh_size));
        }
    };

    /// Select the Gmsh shared library for subsequent CAD calls.
    /// @param[in] p_path UTF-8 path to the library.
    inline void set_gmsh_library(const std::string &p_path)
    {
        detail::check(torchfea_function_GmshSession_set_library(p_path.c_str()));
    }
}
