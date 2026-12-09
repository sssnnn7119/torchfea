#include "cad/occ.h"
#include <BOPAlgo_Builder.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepBuilderAPI_GTransform.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCone.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <BRepPrimAPI_MakeTorus.hxx>
#include <BRepPrimAPI_MakeWedge.hxx>
#include <BRep_Builder.hxx>
#include <FSD_Base64.hxx>
#include <STEPControl_Reader.hxx>
#include <STEPControl_Writer.hxx>
#include <TopExp.hxx>
#include <TopoDS_Compound.hxx>
#include <fstream>
#include <set>
#include <sstream>

namespace torchfea
{
    namespace
    {
        TopoDS_Shape solids(const TopoDS_Shape &p_shape)
        {
            TopTools_IndexedMapOfShape items;
            if (!p_shape.IsNull()) TopExp::MapShapes(p_shape, TopAbs_SOLID, items);
            if (items.IsEmpty()) throw std::invalid_argument("CAD feature produced no solid volume.");
            if (items.Size() == 1) return items(1);
            BRep_Builder builder;
            TopoDS_Compound compound;
            builder.MakeCompound(compound);
            for (int i=1;i<=items.Size();++i) builder.Add(compound, items(i));
            return compound;
        }
    }
    CADOperation::CADOperation(const std::string &p_id) : m_id(p_id)
    {
        if (p_id.empty() || p_id.find_first_not_of(" \t\n\r") != 0 ||
            p_id.find_last_not_of(" \t\n\r") != p_id.size()-1)
            throw std::invalid_argument("Invalid CAD feature id.");
    }
    const TopoDS_Shape &OCCBuilder::entities(const std::string &p_id) const
    {
        const auto it = this->m_live.find(p_id);
        if (it == this->m_live.end()) throw std::invalid_argument("Unknown or consumed CAD feature: " + p_id);
        return it->second;
    }
    TopoDS_Shape OCCBuilder::replay(const std::vector<std::shared_ptr<CADOperation>> &p_operations)
    {
        this->m_live.clear();
        std::set<std::string> used;
        for (const auto &op : p_operations)
        {
            if (!op || !used.insert(op->m_id).second) throw std::invalid_argument("Missing or duplicate CAD feature.");
            try
            {
                const auto output = solids(op->apply_occ(*this));
                for (const auto &id : op->input_ids()) this->m_live.erase(id);
                this->m_live.emplace(op->m_id, output);
            }
            catch (const Standard_Failure &error)
            {
                throw std::runtime_error("OCC feature '" + op->m_id + "' failed: " + error.GetMessageString());
            }
        }
        BRep_Builder builder;
        TopoDS_Compound compound;
        builder.MakeCompound(compound);
        for (const auto &op : p_operations)
            if (this->m_live.contains(op->m_id)) builder.Add(compound, this->m_live.at(op->m_id));
        return solids(compound);
    }
    TopoDS_Shape Box::apply_occ(const OCCBuilder &) const
    {
        if (std::min({this->m_dx,this->m_dy,this->m_dz}) <= 0) throw std::invalid_argument("Box dimensions must be positive.");
        return BRepPrimAPI_MakeBox(gp_Pnt(this->m_x,this->m_y,this->m_z),this->m_dx,this->m_dy,this->m_dz).Shape();
    }
    TopoDS_Shape Wedge::apply_occ(const OCCBuilder &) const
    {
        if (std::min({this->m_dx,this->m_dy,this->m_dz}) <= 0) throw std::invalid_argument("Wedge dimensions must be positive.");
        return BRepPrimAPI_MakeWedge(gp_Ax2(gp_Pnt(this->m_x,this->m_y,this->m_z),gp::DZ(),gp::DX()),this->m_dx,this->m_dy,this->m_dz,this->m_ltx).Shape();
    }
    TopoDS_Shape Cylinder::apply_occ(const OCCBuilder &) const
    {
        const gp_Vec axis(this->m_dx,this->m_dy,this->m_dz);
        if (this->m_radius <= 0 || axis.Magnitude()==0) throw std::invalid_argument("Invalid cylinder radius or axis.");
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(this->m_x,this->m_y,this->m_z),gp_Dir(axis)),this->m_radius,axis.Magnitude()).Shape();
    }
    TopoDS_Shape Cone::apply_occ(const OCCBuilder &) const
    {
        const gp_Vec axis(this->m_dx,this->m_dy,this->m_dz);
        if (std::min(this->m_radius1,this->m_radius2)<0 || axis.Magnitude()==0) throw std::invalid_argument("Invalid cone radii or axis.");
        return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(this->m_x,this->m_y,this->m_z),gp_Dir(axis)),this->m_radius1,this->m_radius2,axis.Magnitude()).Shape();
    }
    TopoDS_Shape Sphere::apply_occ(const OCCBuilder &) const
    {
        if (this->m_radius <= 0) throw std::invalid_argument("Sphere radius must be positive.");
        return BRepPrimAPI_MakeSphere(gp_Pnt(this->m_x,this->m_y,this->m_z),this->m_radius).Shape();
    }
    TopoDS_Shape Torus::apply_occ(const OCCBuilder &) const
    {
        if (std::min(this->m_major_radius,this->m_minor_radius) <= 0) throw std::invalid_argument("Torus radii must be positive.");
        return BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(this->m_x,this->m_y,this->m_z),gp::DZ()),this->m_major_radius,this->m_minor_radius).Shape();
    }
    std::shared_ptr<StepImport> StepImport::from_file(const std::string &p_id,const std::filesystem::path &p_path)
    {
        std::ifstream stream(p_path,std::ios::binary);
        if (!stream) throw std::invalid_argument("Cannot open STEP input: " + p_path.string());
        const std::string bytes{std::istreambuf_iterator<char>(stream),{}};
        if (bytes.empty() || stream.bad()) throw std::invalid_argument("Cannot read STEP file: " + p_path.string());
        const auto encoded=FSD_Base64::Encode(reinterpret_cast<const Standard_Byte *>(bytes.data()),bytes.size());
        return std::make_shared<StepImport>(p_id,p_path.filename().string(),encoded.ToCString());
    }
    TopoDS_Shape StepImport::apply_occ(const OCCBuilder &) const
    {
        const auto bytes=FSD_Base64::Decode(this->m_data.data(),this->m_data.size());
        if (bytes.IsNull() || !bytes->Size()) throw std::invalid_argument("Invalid embedded STEP data.");
        std::istringstream stream(std::string(reinterpret_cast<const char *>(bytes->Data()),bytes->Size()));
        STEPControl_Reader reader;
        if (reader.ReadStream(this->m_filename.c_str(),stream)!=IFSelect_RetDone || !reader.TransferRoots())
            throw std::invalid_argument("Cannot import STEP feature: "+this->m_id);
        return reader.OneShape();
    }
    TopoDS_Shape Fuse::apply_occ(const OCCBuilder &p_context) const
    {
        return BRepAlgoAPI_Fuse(p_context.entities(this->m_object_id),p_context.entities(this->m_tool_id)).Shape();
    }
    TopoDS_Shape Cut::apply_occ(const OCCBuilder &p_context) const
    {
        return BRepAlgoAPI_Cut(p_context.entities(this->m_object_id),p_context.entities(this->m_tool_id)).Shape();
    }
    TopoDS_Shape Intersect::apply_occ(const OCCBuilder &p_context) const
    {
        return BRepAlgoAPI_Common(p_context.entities(this->m_object_id),p_context.entities(this->m_tool_id)).Shape();
    }
    TopoDS_Shape Fragment::apply_occ(const OCCBuilder &p_context) const
    {
        BOPAlgo_Builder builder;
        builder.AddArgument(p_context.entities(this->m_object_id));
        builder.AddArgument(p_context.entities(this->m_tool_id));
        builder.Perform();
        if (builder.HasErrors()) throw std::runtime_error("OCC fragment failed.");
        return builder.Shape();
    }
    TopoDS_Shape Translate::apply_occ(const OCCBuilder &p_context) const
    {
        gp_Trsf transform;
        transform.SetTranslation(gp_Vec(this->m_dx,this->m_dy,this->m_dz));
        return BRepBuilderAPI_Transform(p_context.entities(this->m_input_id),transform).Shape();
    }
    TopoDS_Shape Rotate::apply_occ(const OCCBuilder &p_context) const
    {
        gp_Trsf transform;
        transform.SetRotation(gp_Ax1(gp_Pnt(this->m_x,this->m_y,this->m_z),gp_Dir(this->m_ax,this->m_ay,this->m_az)),this->m_angle);
        return BRepBuilderAPI_Transform(p_context.entities(this->m_input_id),transform).Shape();
    }
    TopoDS_Shape Dilate::apply_occ(const OCCBuilder &p_context) const
    {
        if (!this->m_sx || !this->m_sy || !this->m_sz) throw std::invalid_argument("Scale factors must be non-zero.");
        gp_GTrsf transform(gp_Mat(this->m_sx,0,0,0,this->m_sy,0,0,0,this->m_sz),
                           gp_XYZ(this->m_x*(1-this->m_sx),this->m_y*(1-this->m_sy),this->m_z*(1-this->m_sz)));
        return BRepBuilderAPI_GTransform(p_context.entities(this->m_input_id),transform,true).Shape();
    }
    TopoDS_Shape Mirror::apply_occ(const OCCBuilder &p_context) const
    {
        const gp_Vec normal(this->m_a,this->m_b,this->m_c);
        const gp_Dir unit(normal);
        const auto point=normal.Multiplied(-this->m_d/normal.SquareMagnitude());
        gp_Trsf transform;
        transform.SetMirror(gp_Ax2(gp_Pnt(point.XYZ()),unit));
        return BRepBuilderAPI_Transform(p_context.entities(this->m_input_id),transform).Shape();
    }
    void export_step(const CADHistory &p_history,const std::filesystem::path &p_path)
    {
        const auto shape=OCCBuilder().replay(p_history.m_operations);
        STEPControl_Writer writer;
        if (writer.Transfer(shape,STEPControl_AsIs)!=IFSelect_RetDone) throw std::runtime_error("Cannot transfer CAD solids to STEP.");
        if (writer.Write(p_path.string().c_str())!=IFSelect_RetDone) throw std::runtime_error("Cannot write STEP file: "+p_path.string());
    }
}
