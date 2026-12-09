#include "cad/brep.h"
#include "cad/occ.h"
#include "model/part.h"
#include "model/elements/dimension3/c3d4.h"

#include <gmsh.h_cwrap>
#include <BRepTools.hxx>
#include <BRepGProp.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <ShapeUpgrade_ShapeDivideClosed.hxx>
#include <ShapeBuild_ReShape.hxx>
#include <TopExp.hxx>
#include <TopoDS.hxx>
#include <c10/util/ScopeExit.h>
#include <mutex>
#include <numeric>
#include <random>
#include <set>

namespace torchfea
{
    namespace
    {
        constexpr std::array kinds{TopAbs_VERTEX,TopAbs_EDGE,TopAbs_FACE,TopAbs_SOLID};

        std::vector<double> signature(int p_dim,int p_tag)
        {
            std::vector<double> result;
            if (!p_dim) {gmsh::model::getValue(p_dim,p_tag,{},result);return result;}
            double mass,x,y,z;
            gmsh::model::occ::getMass(p_dim,p_tag,mass);
            gmsh::model::occ::getCenterOfMass(p_dim,p_tag,x,y,z);
            gmsh::model::occ::getMatrixOfInertia(p_dim,p_tag,result);
            result.insert(result.begin(),{mass,x,y,z});
            return result;
        }

        // Transfer a BREP file across the SDK boundary. A Gmsh SDK can embed a different OCCT ABI.
        void import_brep(const TopoDS_Shape &p_shape)
        {
            const auto parent=std::filesystem::temp_directory_path();
            std::random_device random;
            std::filesystem::path dir;
            do {dir=parent/("torchfea-cad-"+std::to_string(random())+"-"+std::to_string(random()));}
            while(!std::filesystem::create_directory(dir));
            const auto path=dir/"mesh.brep";
            const auto cleanup=c10::make_scope_exit([&]{
                std::error_code error;
                std::filesystem::remove(path,error);
                std::filesystem::remove(dir,error);
            });
            if(!BRepTools::Write(p_shape,path.string().c_str())) throw std::runtime_error("Cannot transfer BREP to Gmsh.");
            gmsh::vectorpair entities;
            gmsh::model::occ::importShapes(path.string(),entities);
            gmsh::model::occ::synchronize();
        }
        // Map each original topology index to the Gmsh tags produced by seam splitting.
        std::array<std::map<int,std::set<int>>,4> prepare(const TopoDS_Shape &p_shape)
        {
            ShapeUpgrade_ShapeDivideClosed divider(p_shape);
            divider.SetNbSplitPoints(1);
            const bool split=divider.Perform();
            import_brep(split?divider.Result():p_shape);
            std::array<std::map<int,std::set<int>>,4> groups;
            for(int dim=0;dim<4;++dim)
            {
                gmsh::vectorpair entities;
                gmsh::model::getEntities(entities,dim);
                std::map<int,std::vector<double>> signatures;
                for(const auto &[d,tag]:entities) signatures.emplace(tag,signature(d,tag));
                TopTools_IndexedMapOfShape original,matched;
                std::map<int,int> tags;
                TopExp::MapShapes(p_shape,kinds[dim],original);
                for(int i=1;i<=original.Size();++i)
                {
                    const auto replacement=split?divider.GetContext()->Apply(original(i)):original(i);
                    TopTools_IndexedMapOfShape children;
                    if(!replacement.IsNull()) TopExp::MapShapes(replacement,kinds[dim],children);
                    for(int j=1;j<=children.Size();++j)
                    {
                        const auto &child=children(j);
                        const int key=matched.Add(child);
                        if(!tags.contains(key))
                        {
                            const auto value=entity_signature(child,dim);
                            const auto it=std::ranges::find_if(signatures,[&](const auto &entry){
                                return std::ranges::equal(value,entry.second,[](double a,double b){return std::abs(a-b)<=1e-8+1e-7*std::abs(b);});
                            });
                            if(it==signatures.end()) throw std::runtime_error("Cannot match CAD topology to Gmsh, dimension "+std::to_string(dim)+", entity "+std::to_string(i));
                            tags[key]=it->first;
                            signatures.erase(it);
                        }
                        groups[dim][i].insert(tags.at(key));
                    }
                }
            }
            return groups;
        }
        torch::Tensor indices(const std::set<int64_t> &p_indices)
        {
            return torch::tensor(std::vector<int64_t>(p_indices.begin(),p_indices.end()),torch::kLong);
        }
        std::vector<std::pair<torch::Tensor,int64_t>> face_groups(const std::map<int,std::set<int64_t>> &p_sides)
        {
            std::vector<std::pair<torch::Tensor,int64_t>> result;
            for(const auto &[side,ids]:p_sides) result.emplace_back(indices(ids),side);
            return result;
        }
    }

    std::shared_ptr<Part> create_part(const CADHistory &p_history,const double p_mesh_size)
    {
        if(!std::isfinite(p_mesh_size) || p_mesh_size<=0) throw std::invalid_argument("CAD mesh size must be finite and positive.");
        const auto shape=OCCBuilder().replay(p_history.m_operations);
        static std::mutex gmsh_mutex;
        const std::lock_guard lock(gmsh_mutex);
        if(gmsh::isInitialized()) throw std::runtime_error("CAD meshing requires its own Gmsh session.");
        gmsh::initialize(0,nullptr,false);
        const auto cleanup=c10::make_scope_exit([]{gmsh::finalize();});
        gmsh::option::setNumber("General.Terminal",0);
        gmsh::model::add("torchfea_analysis_mesh");
        const auto groups=prepare(shape);
        gmsh::option::setNumber("Mesh.MeshSizeMin",p_mesh_size);
        gmsh::option::setNumber("Mesh.MeshSizeMax",p_mesh_size);
        gmsh::model::mesh::generate(3);
        std::vector<size_t> tags;
        std::vector<double> coords,params;
        gmsh::model::mesh::getNodes(tags,coords,params);
        std::vector<size_t> order(tags.size());
        std::iota(order.begin(),order.end(),size_t{0});
        std::ranges::sort(order,{},[&](size_t i){return tags[i];});
        std::map<size_t,int64_t> local;
        std::vector<double> points;
        for(const auto i:order)
        {
            local[tags[i]]=local.size();
            points.insert(points.end(),coords.begin()+3*i,coords.begin()+3*i+3);
        }
        auto part=std::make_shared<Part>(torch::tensor(points,torch::kDouble).reshape({-1,3}).to(c10::get_default_dtype_as_scalartype()));
        std::vector<int64_t> connectivity;
        std::map<int,std::set<int64_t>> elements;
        for(const auto &[id,volumes]:groups[3])
        {
            for(const auto tag:volumes)
            {
                std::vector<size_t> ids,nodes;
                gmsh::model::mesh::getElementsByType(4,ids,nodes,tag);
                if(ids.empty() || nodes.size()!=4*ids.size()) throw std::runtime_error("Missing Gmsh tetrahedra in CAD volume.");
                const int64_t start=connectivity.size()/4;
                for(size_t i=0;i<ids.size();++i) elements[id].insert(start+i);
                for(const auto node:nodes) connectivity.push_back(local.at(node));
            }
        }
        const auto n=static_cast<int64_t>(connectivity.size()/4);
        if(!n) throw std::runtime_error("CAD mesh contains no tetrahedra.");
        const auto all_elements=torch::arange(n,torch::kLong);
        auto element=std::make_shared<C3D4>(all_elements,torch::tensor(connectivity,torch::kLong).reshape({n,4}));
        part->add_element(element,"C3D4");
        part->add_element_set("all",all_elements);
        part->add_node_set("all",torch::arange(part->m_nodes.size(0),torch::kLong));

        std::map<std::array<int64_t,3>,std::pair<int64_t,int>> lookup;
        for(int64_t i=0;i<n;++i)
        {
            for(int s=0;s<4;++s)
            {
                const auto face=element->surfaceid_map()[s];
                std::array<int64_t,3> key{connectivity[4*i+face[0]],connectivity[4*i+face[1]],connectivity[4*i+face[2]]};
                std::ranges::sort(key);
                const auto [it,inserted]=lookup.try_emplace(key,i,s);
                if(!inserted) it->second.first=-1;
            }
        }
        std::map<int,std::set<int64_t>> exterior;
        std::set<int64_t> boundary_nodes;
        for(const auto &[key,face]:lookup)
        {
            if(face.first<0) continue;
            exterior[face.second].insert(face.first);
            boundary_nodes.insert(key.begin(),key.end());
        }
        part->m_exterior_surface=p_history.m_exterior_surface;
        part->add_surface_set(part->m_exterior_surface,face_groups(exterior));
        part->add_node_set("surface_all",indices(boundary_nodes));

        std::map<int,std::map<int,std::set<int64_t>>> surfaces;
        std::map<int,std::set<int64_t>> surface_nodes;
        for(const auto &[id,children]:groups[2]) for(const auto tag:children)
        {
            std::vector<size_t> ids,nodes;
            gmsh::model::mesh::getElementsByType(2,ids,nodes,tag);
            for(size_t i=0;i<nodes.size();i+=3)
            {
                std::array<int64_t,3> key{local.at(nodes[i]),local.at(nodes[i+1]),local.at(nodes[i+2])};
                std::ranges::sort(key);
                const auto [row,side]=lookup.at(key);
                if(row<0) continue;
                surface_nodes[id].insert(key.begin(),key.end());
                surfaces[id][side].insert(row);
            }
        }
        for(const auto &selection:p_history.m_sets)
        {
            const auto &name=selection.m_name;
            const auto &selector=selection.m_selector;
            const bool all=selector=="cad:all";
            const auto split=selector.rfind(':');
            const auto kind=selector.substr(0,split);
            int id=0;
            if(!all)
            {
                const auto number=selector.substr(split+1);
                size_t end=0;
                id=std::stoi(number,&end);
                if(end!=number.size() || id<=0) throw std::invalid_argument("Invalid CAD selector: "+selector);
            }
            if(selection.m_kind=="surface" && (all || kind=="cad:surface"))
            {
                const std::string generated="surface_"+name+"_nodes";
                if(part->m_surfaces.contains(name) || part->m_set_nodes.contains(generated)) throw std::invalid_argument("Duplicate CAD surface set: "+name);
                part->add_surface_set(name,face_groups(all?exterior:surfaces.at(id)));
                part->add_node_set(generated,indices(all?boundary_nodes:surface_nodes.at(id)));
            }
            else if(selection.m_kind=="element" && (all || kind=="cad:volume"))
            {
                if(part->m_set_elements.contains(name)) throw std::invalid_argument("Duplicate CAD element set: "+name);
                part->add_element_set(name,all?all_elements:indices(elements.at(id)));
            }
            else if(selection.m_kind=="node")
            {
                if(part->m_set_nodes.contains(name)) throw std::invalid_argument("Duplicate CAD node set: "+name);
                if(all) part->add_node_set(name,part->m_set_nodes.at("all"));
                else if(kind=="cad:surface") part->add_node_set(name,indices(surface_nodes.at(id)));
                else if(kind=="cad:curve" || kind=="cad:vertex")
                {
                    const int dim=kind=="cad:curve"?1:0;
                    std::set<int64_t> selected;
                    for(const auto tag:groups[dim].at(id))
                    {
                        gmsh::model::mesh::getNodes(tags,coords,params,dim,tag,true,false);
                        for(const auto node:tags) selected.insert(local.at(node));
                    }
                    part->add_node_set(name,indices(selected));
                }
                else throw std::invalid_argument("Invalid CAD node selector: "+selector);
            }
            else throw std::invalid_argument("Invalid CAD selector for set: "+name);
        }
        return part;
    }
}
