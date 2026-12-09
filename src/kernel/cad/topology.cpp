#include "cad/brep.h"
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepBuilderAPI_NurbsConvert.hxx>
#include <BRepGProp.hxx>
#include <BRepTools.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Wire.hxx>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace torchfea
{
        std::vector<double> entity_signature(const TopoDS_Shape &p_shape, int p_dim)
        {
            if (!p_dim)
            {
                const auto point=BRep_Tool::Pnt(TopoDS::Vertex(p_shape));
                return {point.X(),point.Y(),point.Z()};
            }
            GProp_GProps props;
            if(p_dim==1) BRepGProp::LinearProperties(p_shape,props);
            if(p_dim==2) BRepGProp::SurfaceProperties(p_shape,props);
            if(p_dim==3) BRepGProp::VolumeProperties(p_shape,props);
            const auto center=props.CentreOfMass();
            std::vector<double> result{props.Mass(),center.X(),center.Y(),center.Z()};
            const auto inertia=props.MatrixOfInertia();
            for(int i=1;i<=3;++i) for(int j=1;j<=3;++j) result.push_back(inertia(i,j));
            return result;
        }
    namespace
    {
        template<class Records>
        std::vector<std::string> match_entity_names(const TopTools_IndexedMapOfShape &p_shapes,const int p_dim,
                                                     const std::string &p_prefix,const Records *p_saved)
        {
            std::vector<std::string> result(p_shapes.Size()+1);
            if(p_saved && p_saved->size()!=static_cast<size_t>(p_shapes.Size())) throw std::invalid_argument("CAD topology count changed: "+p_prefix);
            for(int i=1;i<=p_shapes.Size();++i)
            {
                if(!p_saved){result[i]=p_prefix+"_"+std::to_string(i-1);continue;}
                const auto value=entity_signature(p_shapes(i),p_dim);
                for(const auto &[name,item]:*p_saved)
                {
                    const auto &signature=[&]() -> const auto & {
                        if constexpr(requires{item.m_signature;}) return item.m_signature;
                        else return item.m_coordinates;
                    }();
                    if(std::ranges::equal(value,signature,[](double a,double b){return std::abs(a-b)<=1e-8+1e-7*std::abs(b);}))
                    {
                        if(!result[i].empty() || std::ranges::find(result,name)!=result.end()) throw std::invalid_argument("Ambiguous CAD entity: "+name);
                        result[i]=name;
                    }
                }
                if(result[i].empty()) throw std::invalid_argument("Cannot restore CAD "+p_prefix+" name.");
            }
            return result;
        }
        std::string curve_type(const GeomAbs_CurveType p_type)
        {
            switch(p_type){
                case GeomAbs_Line:return "Line"; case GeomAbs_Circle:return "Circle";case GeomAbs_Ellipse:return "Ellipse";
                case GeomAbs_Hyperbola:return "Hyperbola"; case GeomAbs_Parabola:return "Parabola";case GeomAbs_BezierCurve:return "Bezier";
                case GeomAbs_BSplineCurve:return "BSpline";case GeomAbs_OffsetCurve:return "Offset";default:return "Other";
            }
        }
        std::string surface_type(const GeomAbs_SurfaceType p_type)
        {
            switch(p_type){
                case GeomAbs_Plane:return "Plane";case GeomAbs_Cylinder:return "Cylinder";case GeomAbs_Cone:return "Cone";case GeomAbs_Sphere:return "Sphere";
                case GeomAbs_Torus:return "Torus";case GeomAbs_BezierSurface:return "Bezier surface";case GeomAbs_BSplineSurface:return "BSpline surface";
                case GeomAbs_SurfaceOfRevolution:return "Surface of revolution";case GeomAbs_SurfaceOfExtrusion:return "Surface of extrusion";case GeomAbs_OffsetSurface:return "Offset surface";default:return "Other";
            }
        }
    }
    BREPTopology read_brep_topology(const TopoDS_Shape &p_shape,const BREPTopology *p_previous)
    {
        TopTools_IndexedMapOfShape faces,edges,vertices;
        TopExp::MapShapes(p_shape,TopAbs_FACE,faces);
        TopExp::MapShapes(p_shape,TopAbs_EDGE,edges);
        TopExp::MapShapes(p_shape,TopAbs_VERTEX,vertices);
        const auto vertex_names=match_entity_names(vertices,0,"vertex",p_previous?&p_previous->m_vertices:nullptr);
        const auto edge_names=match_entity_names(edges,1,"edge",p_previous?&p_previous->m_edges:nullptr);
        BREPTopology topology;
        for(int i=1;i<=vertices.Size();++i)
        {
            const auto &name=vertex_names[i];
            const auto p=BRep_Tool::Pnt(TopoDS::Vertex(vertices(i)));
            topology.m_vertices.emplace(name,BREPVertex{name,{p.X(),p.Y(),p.Z()},{}});
            topology.m_vertex_tags[name]=i;
        }
        for(int i=1;i<=edges.Size();++i)
        {
            const auto edge=TopoDS::Edge(edges(i));
            const auto &name=edge_names[i];
            auto &record=topology.m_edges[name];
            record.m_name=name;
            record.m_signature=entity_signature(edge,1);
            if(!BRep_Tool::Degenerated(edge))
            {
                BRepAdaptor_Curve curve(edge);
                record.m_geometry_type=curve_type(curve.GetType());
                record.m_parameter_bounds={curve.FirstParameter(),curve.LastParameter()};
            }
            else record.m_geometry_type="Degenerated";
            TopoDS_Vertex first,last;
            TopExp::Vertices(edge,first,last);
            for(const auto &vertex:{first,last}) if(!vertex.IsNull())
            {
                const auto &v=vertex_names[vertices.FindIndex(vertex)];
                record.m_vertices.push_back(v);
                auto &adjacent=topology.m_vertices.at(v).m_edges;
                if(adjacent.empty() || adjacent.back()!=name) adjacent.push_back(name);
            }
            topology.m_edge_tags[name]=i;
        }
        const auto boundary_key=[](std::vector<std::vector<std::string>> loops){
            for(auto &loop:loops) std::ranges::sort(loop);
            std::ranges::sort(loops);
            return loops;
        };
        for(int i=1;i<=faces.Size();++i)
        {
            const auto face=TopoDS::Face(faces(i));
            BREPFace record;
            record.m_geometry_type=surface_type(BRepAdaptor_Surface(face).GetType());
            record.m_signature=entity_signature(face,2);
            BRepTools::UVBounds(face,record.m_parameter_bounds[0][0],record.m_parameter_bounds[0][1],record.m_parameter_bounds[1][0],record.m_parameter_bounds[1][1]);
            for(TopExp_Explorer it(face,TopAbs_WIRE);it.More();it.Next())
            {
                auto &loop=record.m_loops.emplace_back();
                for(BRepTools_WireExplorer walk(TopoDS::Wire(it.Current()),face);walk.More();walk.Next())
                    loop.push_back(edge_names[edges.FindIndex(walk.Current())]);
            }
            if(p_previous)
            {
                const auto key=boundary_key(record.m_loops);
                for(const auto &[name,old]:p_previous->m_faces) if(boundary_key(old.m_loops)==key)
                {
                    if(!record.m_name.empty()) throw std::invalid_argument("Ambiguous CAD face boundary.");
                    record.m_name=name;
                }
                if(record.m_name.empty() || topology.m_faces.contains(record.m_name)) throw std::invalid_argument("Cannot restore CAD face by boundary.");
            }
            else record.m_name="face_"+std::to_string(i-1);
            for(const auto &loop:record.m_loops) for(const auto &name:loop)
            {
                auto &adjacent=topology.m_edges.at(name).m_faces;
                if(adjacent.empty() || adjacent.back()!=record.m_name) adjacent.push_back(record.m_name);
            }
            topology.m_face_tags[record.m_name]=i;
            topology.m_faces.emplace(record.m_name,record);
        }
        if(p_previous && topology.m_faces.size()!=p_previous->m_faces.size()) throw std::invalid_argument("CAD face topology changed.");
        return topology;
    }
    TopoDS_Shape convert_faces_to_nurbs(const TopoDS_Shape &p_shape)
    {
        BRepBuilderAPI_NurbsConvert converter(p_shape,true);
        if(!converter.IsDone()) throw std::runtime_error("OCC could not convert the BREP to NURBS.");
        return converter.Shape();
    }
}
