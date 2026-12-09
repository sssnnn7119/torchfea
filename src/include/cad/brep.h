#pragma once
#include <TopoDS_Shape.hxx>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace torchfea
{
    /// Vertex of the exact boundary representation.
    struct BREPVertex
    {
        std::string m_name; ///< Persistent vertex name.
        std::array<double,3> m_coordinates; ///< World position.
        std::vector<std::string> m_edges; ///< Incident edges.
    };
    /// Curve with its adjacent faces and endpoints.
    struct BREPEdge
    {
        std::string m_name; ///< Persistent edge name.
        std::string m_geometry_type; ///< OCC curve type.
        std::vector<std::string> m_vertices; ///< Endpoint names.
        std::vector<std::string> m_faces; ///< Adjacent faces.
        std::vector<double> m_signature; ///< Length, centroid and inertia.
        std::array<double,2> m_parameter_bounds; ///< First and last curve parameters.
    };
    /// Trimmed surface including its boundary wires.
    struct BREPFace
    {
        std::string m_name; ///< Persistent face name.
        std::string m_geometry_type; ///< OCC surface type.
        std::vector<std::vector<std::string>> m_loops; ///< Ordered edges per wire.
        std::array<std::array<double,2>,2> m_parameter_bounds; ///< U and V intervals.
        std::vector<double> m_signature; ///< Area, centroid and inertia.
        bool is_nurbs() const {return this->m_geometry_type=="BSpline surface";}
    };
    /// Named geometry and one-based native topology indices.
    struct BREPTopology
    {
        std::map<std::string,BREPFace> m_faces;
        std::map<std::string,BREPEdge> m_edges;
        std::map<std::string,BREPVertex> m_vertices;
        std::map<std::string,int> m_face_tags,m_edge_tags,m_vertex_tags;
    };
    /// Returns coordinates or mass properties for p_shape of dimension p_dimension.
    std::vector<double> entity_signature(const TopoDS_Shape &p_shape,int p_dimension);
    /// Reads exact topology from p_shape. With p_previous, restores names after reimport.
    BREPTopology read_brep_topology(const TopoDS_Shape &p_shape,const BREPTopology *p_previous=nullptr);
    /// Converts p_shape to trimmed NURBS while retaining shared topology.
    TopoDS_Shape convert_faces_to_nurbs(const TopoDS_Shape &p_shape);
}
