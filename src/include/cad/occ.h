#pragma once
#include "cad/history.h"
#include <TopoDS_Shape.hxx>

namespace torchfea
{
    /// Replays ordered operations, consuming each input exactly once.
    class OCCBuilder
    {
      public:
        /// Returns the current shape of the live feature p_id.
        const TopoDS_Shape &entities(const std::string &p_id) const;
        /// Builds the final solids of p_operations in feature order.
        TopoDS_Shape replay(const std::vector<std::shared_ptr<CADOperation>> &p_operations);
      private:
        std::map<std::string, TopoDS_Shape> m_live;
    };

    /// Display data for one CAD face, indexing the shared CADPreview points.
    struct CADPreviewFace
    {
        int m_surface_tag; ///< One-based topology identifier.
        std::vector<int> m_volume_tags; ///< Incident final solids.
        std::vector<std::array<int64_t, 3>> m_triangles; ///< Oriented zero-based triangles.
        std::map<int, std::vector<std::array<int64_t, 2>>> m_edge_lines; ///< Boundary polylines by edge.
    };
    /// Tessellation and persistent topology identifiers of a replayed history.
    struct CADPreview
    {
        std::vector<std::array<double, 3>> m_points; ///< World coordinates of tessellation nodes.
        std::vector<CADPreviewFace> m_faces; ///< Face records in topology order.
        std::map<int, std::array<double, 3>> m_vertices; ///< Exact CAD vertex positions by tag.
    };
    /// Exports the final solids of p_history to the STEP file p_path.
    void export_step(const CADHistory &p_history, const std::filesystem::path &p_path);
    /// Creates a face-wise display triangulation of p_history.
    CADPreview preview_brep(const CADHistory &p_history);
    /// Encodes the shared display coordinates and face records of p_history for language bindings.
    std::string preview_json(const CADHistory &p_history);
    /// Generates tetrahedra and resolves p_history selections at p_mesh_size.
    std::shared_ptr<Part> create_part(const CADHistory &p_history, double p_mesh_size);
}
