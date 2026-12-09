#include "cad/occ.h"
#include <cctype>
#include <set>

namespace torchfea
{
    namespace
    {
        std::string trimmed(const std::string &p_value)
        {
            const auto first = p_value.find_first_not_of(" \t\n\r");
            return first == std::string::npos ? "" : p_value.substr(first,p_value.find_last_not_of(" \t\n\r")-first+1);
        }
    }
    CADSetDefinition::CADSetDefinition(std::string p_name,std::string p_kind,std::string p_selector)
        : m_name(trimmed(p_name)),m_kind(trimmed(p_kind)),m_selector(trimmed(p_selector))
    {
        std::ranges::transform(this->m_kind,this->m_kind.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
        if (this->m_name.empty() || (this->m_kind!="node" && this->m_kind!="element" && this->m_kind!="surface") || !this->m_selector.starts_with("cad:"))
            throw std::invalid_argument("Invalid CAD selection: "+this->m_name);
    }
    std::shared_ptr<CADOperation> CADHistory::add(std::shared_ptr<CADOperation> p_operation)
    {
        if (!p_operation || std::ranges::any_of(this->m_operations,[&](const auto &op){return op->m_id==p_operation->m_id;}))
            throw std::invalid_argument("Missing or duplicate CAD feature.");
        this->m_operations.push_back(p_operation);
        return p_operation;
    }
    std::string CADHistory::next_id(const std::string &p_type) const
    {
        std::set<std::string> used;
        for (const auto &op:this->m_operations) used.insert(op->m_id);
        for (int i=1;;++i)
        {
            const auto id=p_type+"-"+std::to_string(i);
            if (!used.contains(id)) return id;
        }
    }
    std::vector<std::string> CADHistory::final_feature_ids() const
    {
        std::set<std::string> consumed;
        for (const auto &op:this->m_operations)
            for (const auto &input:op->input_ids()) consumed.insert(input);
        std::vector<std::string> ids;
        for (const auto &op:this->m_operations) if (!consumed.contains(op->m_id)) ids.push_back(op->m_id);
        return ids;
    }
    std::shared_ptr<StepImport> CADHistory::import_step(const std::filesystem::path &p_path)
    {
        auto op=StepImport::from_file(this->next_id("StepImport"),p_path);
        this->add(op);
        return op;
    }
    CADSetDefinition CADHistory::add_set(const CADSetDefinition &p_selection)
    {
        for (const auto &item:this->m_sets) if (item.m_name==p_selection.m_name && item.m_kind==p_selection.m_kind) throw std::invalid_argument("Duplicate CAD selection: "+item.m_name);
        this->m_sets.push_back(p_selection);
        return p_selection;
    }
    CADSetDefinition CADHistory::set_set(const std::string &p_name,const std::string &p_kind,const std::string &p_selector)
    {
        CADSetDefinition item(p_name,p_kind,p_selector=="all"?"cad:all":p_selector);
        this->remove_set(item.m_name,item.m_kind);
        return this->add_set(item);
    }
    void CADHistory::remove_set(const std::string &p_name,const std::string &p_kind)
    {
        const CADSetDefinition target(p_name,p_kind,"cad:all");
        std::erase_if(this->m_sets,[&](const auto &s){return s.m_name==target.m_name && s.m_kind==target.m_kind;});
    }
    CADPreview CADHistory::preview() const {return preview_brep(*this);}
    std::shared_ptr<Part> CADHistory::mesh(const double p_mesh_size)
    {
        auto part=create_part(*this,p_mesh_size);
        this->m_mesh_size=p_mesh_size;
        return part;
    }
    std::shared_ptr<CADHistory> CADModel::add_part(const std::string &p_name,std::shared_ptr<CADHistory> p_history)
    {
        if (this->m_parts.contains(trimmed(p_name))) throw std::invalid_argument("Duplicate CAD part: "+p_name);
        return this->set_part(p_name,p_history?p_history:std::make_shared<CADHistory>());
    }
    std::shared_ptr<CADHistory> CADModel::set_part(const std::string &p_name,std::shared_ptr<CADHistory> p_history)
    {
        const auto name=trimmed(p_name);
        if (name.empty() || !p_history) throw std::invalid_argument("CAD part needs a name and history.");
        this->m_parts.insert_or_assign(name,p_history);
        return p_history;
    }
    std::shared_ptr<CADHistory> CADModel::get_part(const std::string &p_name) const {return this->m_parts.at(p_name);}
    void CADModel::delete_part(const std::string &p_name) {if (!this->m_parts.erase(p_name)) throw std::out_of_range("Unknown CAD part: "+p_name);}
    std::shared_ptr<StepImport> CADModel::import_step(const std::string &p_name,const std::filesystem::path &p_path) {return this->get_part(p_name)->import_step(p_path);}
    CADPreview CADModel::preview_part(const std::string &p_name) const {return this->get_part(p_name)->preview();}
    std::shared_ptr<Part> CADModel::mesh_part(const std::string &p_name,std::optional<double> p_mesh_size)
    {
        if (!p_mesh_size) p_mesh_size=this->m_mesh_size;
        if (!p_mesh_size) throw std::invalid_argument("A CAD mesh size is required.");
        auto part=this->get_part(p_name)->mesh(*p_mesh_size);
        this->m_mesh_size=p_mesh_size;
        return part;
    }
    std::shared_ptr<Box> CADHistory::add_box(double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz)
    {
        auto feature = std::make_shared<Box>(this->next_id("Box"), p_x, p_y, p_z, p_dx, p_dy, p_dz);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Wedge> CADHistory::add_wedge(double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx)
    {
        auto feature = std::make_shared<Wedge>(this->next_id("Wedge"), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_ltx);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Cylinder> CADHistory::add_cylinder(double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius)
    {
        auto feature = std::make_shared<Cylinder>(this->next_id("Cylinder"), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Sphere> CADHistory::add_sphere(double p_x, double p_y, double p_z, double p_radius)
    {
        auto feature = std::make_shared<Sphere>(this->next_id("Sphere"), p_x, p_y, p_z, p_radius);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Cone> CADHistory::add_cone(double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2)
    {
        auto feature = std::make_shared<Cone>(this->next_id("Cone"), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius1, p_radius2);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Torus> CADHistory::add_torus(double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius)
    {
        auto feature = std::make_shared<Torus>(this->next_id("Torus"), p_x, p_y, p_z, p_major_radius, p_minor_radius);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Fuse> CADHistory::fuse(const std::string &p_object_id, const std::string &p_tool_id)
    {
        auto feature = std::make_shared<Fuse>(this->next_id("Fuse"), p_object_id, p_tool_id);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Cut> CADHistory::cut(const std::string &p_object_id, const std::string &p_tool_id)
    {
        auto feature = std::make_shared<Cut>(this->next_id("Cut"), p_object_id, p_tool_id);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Intersect> CADHistory::intersect(const std::string &p_object_id, const std::string &p_tool_id)
    {
        auto feature = std::make_shared<Intersect>(this->next_id("Intersect"), p_object_id, p_tool_id);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Fragment> CADHistory::fragment(const std::string &p_object_id, const std::string &p_tool_id)
    {
        auto feature = std::make_shared<Fragment>(this->next_id("Fragment"), p_object_id, p_tool_id);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Translate> CADHistory::translate(const std::string &p_input_id, double p_dx, double p_dy, double p_dz)
    {
        auto feature = std::make_shared<Translate>(this->next_id("Translate"), p_input_id, p_dx, p_dy, p_dz);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Rotate> CADHistory::rotate(const std::string &p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle)
    {
        auto feature = std::make_shared<Rotate>(this->next_id("Rotate"), p_input_id, p_x, p_y, p_z, p_ax, p_ay, p_az, p_angle);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Dilate> CADHistory::dilate(const std::string &p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz)
    {
        auto feature = std::make_shared<Dilate>(this->next_id("Dilate"), p_input_id, p_x, p_y, p_z, p_sx, p_sy, p_sz);
        this->add(feature);
        return feature;
    }
    std::shared_ptr<Mirror> CADHistory::mirror(const std::string &p_input_id, double p_a, double p_b, double p_c, double p_d)
    {
        auto feature = std::make_shared<Mirror>(this->next_id("Mirror"), p_input_id, p_a, p_b, p_c, p_d);
        this->add(feature);
        return feature;
    }
}
