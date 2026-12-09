#include "cad/occ.h"
#include <BRepBndLib.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Tool.hxx>
#include <TopExp.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Edge.hxx>
#include <iomanip>
#include <sstream>
#include <TopExp_Explorer.hxx>

namespace torchfea
{
    CADPreview preview_brep(const CADHistory &p_history)
    {
        const auto shape=OCCBuilder().replay(p_history.m_operations);
        TopTools_IndexedMapOfShape faces,edges,vertices,solids;
        TopExp::MapShapes(shape,TopAbs_FACE,faces);
        TopExp::MapShapes(shape,TopAbs_EDGE,edges);
        TopExp::MapShapes(shape,TopAbs_VERTEX,vertices);
        TopExp::MapShapes(shape,TopAbs_SOLID,solids);
        double extent=0;
        std::map<int,std::vector<int>> owners;
        for(int i=1;i<=solids.Size();++i)
        {
            Bnd_Box box;
            BRepBndLib::Add(solids(i),box);
            const auto span=box.CornerMax().XYZ()-box.CornerMin().XYZ();
            extent=std::max({extent,span.X(),span.Y(),span.Z()});
            TopTools_IndexedMapOfShape boundary;
            TopExp::MapShapes(solids(i),TopAbs_FACE,boundary);
            for(int j=1;j<=boundary.Size();++j) owners[faces.FindIndex(boundary(j))].push_back(i);
        }
        BRepMesh_IncrementalMesh mesher(shape,std::max(extent/1000.,1e-8),false,0.15,true);
        if(!mesher.IsDone()) throw std::runtime_error("OCC preview triangulation failed.");
        CADPreview result;
        for(int i=1;i<=vertices.Size();++i)
        {
            const auto point=BRep_Tool::Pnt(TopoDS::Vertex(vertices(i)));
            result.m_vertices[i]={point.X(),point.Y(),point.Z()};
        }
        for(int i=1;i<=faces.Size();++i)
        {
            const auto face=TopoDS::Face(faces(i));
            TopLoc_Location location;
            const auto mesh=BRep_Tool::Triangulation(face,location);
            if(mesh.IsNull() || !mesh->NbTriangles()) throw std::runtime_error("Missing OCC face triangulation.");
            const auto offset=static_cast<int64_t>(result.m_points.size())-1;
            auto &record=result.m_faces.emplace_back();
            record.m_surface_tag=i;
            record.m_volume_tags=owners.at(i);
            for(int j=1;j<=mesh->NbNodes();++j)
            {
                const auto p=mesh->Node(j).Transformed(location.Transformation());
                result.m_points.push_back({p.X(),p.Y(),p.Z()});
            }
            for(int j=1;j<=mesh->NbTriangles();++j)
            {
                int a,b,c;
                mesh->Triangle(j).Get(a,b,c);
                if(face.Orientation()==TopAbs_REVERSED) std::swap(b,c);
                record.m_triangles.push_back({a+offset,b+offset,c+offset});
            }
            for(TopExp_Explorer it(face,TopAbs_EDGE);it.More();it.Next())
            {
                const auto edge=TopoDS::Edge(it.Current());
                const int tag=edges.FindIndex(edge);
                if(BRep_Tool::Degenerated(edge) || record.m_edge_lines.contains(tag)) continue;
                const auto poly=BRep_Tool::PolygonOnTriangulation(edge,mesh,location);
                if(poly.IsNull()) throw std::runtime_error("Missing OCC edge polyline.");
                auto &lines=record.m_edge_lines[tag];
                for(int j=2;j<=poly->NbNodes();++j) lines.push_back({poly->Node(j-1)+offset,poly->Node(j)+offset});
            }
        }
        return result;
    }
    namespace
    {
        template<class Range,class Writer>
        void json_array(std::ostream &p_out,const Range &p_values,Writer p_write)
        {
            p_out << '[';
            bool first=true;
            for(const auto &v:p_values)
            {
                if(!first) p_out << ',';
                p_write(v);
                first=false;
            }
            p_out << ']';
        }
    }
    std::string preview_json(const CADHistory &p_history)
    {
        const auto preview=p_history.preview();
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto row=[&](const auto &v){json_array(out,v,[&](auto n){out<<n;});};
        out << "{\"points\":";
        json_array(out,preview.m_points,row);
        out << ",\"vertices\":";
        json_array(out,preview.m_vertices,[&](const auto &v){out<<'['<<v.first<<',';row(v.second);out<<']';});
        out << ",\"faces\":";
        json_array(out,preview.m_faces,[&](const auto &face){
            out << "{\"surface_tag\":" << face.m_surface_tag << ",\"triangles\":";
            json_array(out,face.m_triangles,row);
            out << ",\"volume_tags\":";
            row(face.m_volume_tags);
            out << ",\"edge_lines\":";
            json_array(out,face.m_edge_lines,[&](const auto &edge){
                out << "{\"edge_tag\":" << edge.first << ",\"lines\":";
                json_array(out,edge.second,row);
                out << '}';
            });
            out << '}';
        });
        out << '}';
        return out.str();
    }
}
