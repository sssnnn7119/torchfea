#include "cad/history.h"
#include "detail/serialization.h"

namespace torchfea
{
    c10::impl::GenericDict CADOperation::attribute_values() const
    {
        auto values = Serializable::attribute_values();
        values.insert("id", _serialize_obj(this->m_id));
        return values;
    }
    Box::Box(const std::string &p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_dx(p_dx), m_dy(p_dy), m_dz(p_dz)
    {
    }
    c10::impl::GenericDict Box::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("dx", _serialize_obj(this->m_dx));
        values.insert("dy", _serialize_obj(this->m_dy));
        values.insert("dz", _serialize_obj(this->m_dz));
        return values;
    }
    Wedge::Wedge(const std::string &p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_dx(p_dx), m_dy(p_dy), m_dz(p_dz), m_ltx(p_ltx)
    {
    }
    c10::impl::GenericDict Wedge::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("dx", _serialize_obj(this->m_dx));
        values.insert("dy", _serialize_obj(this->m_dy));
        values.insert("dz", _serialize_obj(this->m_dz));
        values.insert("ltx", _serialize_obj(this->m_ltx));
        return values;
    }
    Cylinder::Cylinder(const std::string &p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_dx(p_dx), m_dy(p_dy), m_dz(p_dz), m_radius(p_radius)
    {
    }
    c10::impl::GenericDict Cylinder::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("dx", _serialize_obj(this->m_dx));
        values.insert("dy", _serialize_obj(this->m_dy));
        values.insert("dz", _serialize_obj(this->m_dz));
        values.insert("radius", _serialize_obj(this->m_radius));
        return values;
    }
    Sphere::Sphere(const std::string &p_id, double p_x, double p_y, double p_z, double p_radius)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_radius(p_radius)
    {
    }
    c10::impl::GenericDict Sphere::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("radius", _serialize_obj(this->m_radius));
        return values;
    }
    Cone::Cone(const std::string &p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_dx(p_dx), m_dy(p_dy), m_dz(p_dz), m_radius1(p_radius1), m_radius2(p_radius2)
    {
    }
    c10::impl::GenericDict Cone::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("dx", _serialize_obj(this->m_dx));
        values.insert("dy", _serialize_obj(this->m_dy));
        values.insert("dz", _serialize_obj(this->m_dz));
        values.insert("radius1", _serialize_obj(this->m_radius1));
        values.insert("radius2", _serialize_obj(this->m_radius2));
        return values;
    }
    Torus::Torus(const std::string &p_id, double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius)
        : PrimitiveOperation(p_id), m_x(p_x), m_y(p_y), m_z(p_z), m_major_radius(p_major_radius), m_minor_radius(p_minor_radius)
    {
    }
    c10::impl::GenericDict Torus::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("major_radius", _serialize_obj(this->m_major_radius));
        values.insert("minor_radius", _serialize_obj(this->m_minor_radius));
        return values;
    }
    StepImport::StepImport(const std::string &p_id, const std::string &p_filename, const std::string &p_data)
        : PrimitiveOperation(p_id), m_filename(p_filename), m_data(p_data)
    {
        if (this->m_filename.empty() || this->m_data.empty()) throw std::invalid_argument("STEP filename and contents are required.");
    }
    c10::impl::GenericDict StepImport::attribute_values() const
    {
        auto values = PrimitiveOperation::attribute_values();
        values.insert("filename", _serialize_obj(this->m_filename));
        values.insert("data", _serialize_obj(this->m_data));
        return values;
    }
    BooleanOperation::BooleanOperation(const std::string &p_id, const std::string &p_object_id, const std::string &p_tool_id)
        : CADOperation(p_id), m_object_id(p_object_id), m_tool_id(p_tool_id)
    {
        if (this->m_object_id.empty() || this->m_tool_id.empty() || this->m_object_id == this->m_tool_id) throw std::invalid_argument("Boolean operands must be distinct live features.");
    }
    c10::impl::GenericDict BooleanOperation::attribute_values() const
    {
        auto values = CADOperation::attribute_values();
        values.insert("object_id", _serialize_obj(this->m_object_id));
        values.insert("tool_id", _serialize_obj(this->m_tool_id));
        return values;
    }
    TransformOperation::TransformOperation(const std::string &p_id, const std::string &p_input_id)
        : CADOperation(p_id), m_input_id(p_input_id)
    {
        if (this->m_input_id.empty()) throw std::invalid_argument("A transform needs an input feature.");
    }
    c10::impl::GenericDict TransformOperation::attribute_values() const
    {
        auto values = CADOperation::attribute_values();
        values.insert("input_id", _serialize_obj(this->m_input_id));
        return values;
    }
    Translate::Translate(const std::string &p_id, const std::string &p_input_id, double p_dx, double p_dy, double p_dz)
        : TransformOperation(p_id, p_input_id), m_dx(p_dx), m_dy(p_dy), m_dz(p_dz)
    {
    }
    c10::impl::GenericDict Translate::attribute_values() const
    {
        auto values = TransformOperation::attribute_values();
        values.insert("dx", _serialize_obj(this->m_dx));
        values.insert("dy", _serialize_obj(this->m_dy));
        values.insert("dz", _serialize_obj(this->m_dz));
        return values;
    }
    Rotate::Rotate(const std::string &p_id, const std::string &p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle)
        : TransformOperation(p_id, p_input_id), m_x(p_x), m_y(p_y), m_z(p_z), m_ax(p_ax), m_ay(p_ay), m_az(p_az), m_angle(p_angle)
    {
    }
    c10::impl::GenericDict Rotate::attribute_values() const
    {
        auto values = TransformOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("ax", _serialize_obj(this->m_ax));
        values.insert("ay", _serialize_obj(this->m_ay));
        values.insert("az", _serialize_obj(this->m_az));
        values.insert("angle", _serialize_obj(this->m_angle));
        return values;
    }
    Dilate::Dilate(const std::string &p_id, const std::string &p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz)
        : TransformOperation(p_id, p_input_id), m_x(p_x), m_y(p_y), m_z(p_z), m_sx(p_sx), m_sy(p_sy), m_sz(p_sz)
    {
    }
    c10::impl::GenericDict Dilate::attribute_values() const
    {
        auto values = TransformOperation::attribute_values();
        values.insert("x", _serialize_obj(this->m_x));
        values.insert("y", _serialize_obj(this->m_y));
        values.insert("z", _serialize_obj(this->m_z));
        values.insert("sx", _serialize_obj(this->m_sx));
        values.insert("sy", _serialize_obj(this->m_sy));
        values.insert("sz", _serialize_obj(this->m_sz));
        return values;
    }
    Mirror::Mirror(const std::string &p_id, const std::string &p_input_id, double p_a, double p_b, double p_c, double p_d)
        : TransformOperation(p_id, p_input_id), m_a(p_a), m_b(p_b), m_c(p_c), m_d(p_d)
    {
    }
    c10::impl::GenericDict Mirror::attribute_values() const
    {
        auto values = TransformOperation::attribute_values();
        values.insert("a", _serialize_obj(this->m_a));
        values.insert("b", _serialize_obj(this->m_b));
        values.insert("c", _serialize_obj(this->m_c));
        values.insert("d", _serialize_obj(this->m_d));
        return values;
    }
    c10::impl::GenericDict CADSetDefinition::attribute_values() const
    {
        auto fields=detail::dictionary();
        fields.insert("name",_serialize_obj(this->m_name));
        fields.insert("kind",_serialize_obj(this->m_kind));
        fields.insert("selector",_serialize_obj(this->m_selector));
        return fields;
    }
    c10::impl::GenericDict CADHistory::attribute_values() const
    {
        auto fields=detail::dictionary();
        auto ops=detail::list();
        for (const auto &op:this->m_operations) ops.push_back(op->_serialize());
        fields.insert("operations",detail::tagged(ops,"list"));
        auto sets=detail::list();
        for (const auto &item:this->m_sets) sets.push_back(item._serialize());
        fields.insert("sets",detail::tagged(sets,"list"));
        if (this->m_mesh_size) fields.insert("mesh_size",_serialize_obj(*this->m_mesh_size));
        fields.insert("exterior_surface",_serialize_obj(this->m_exterior_surface));
        return fields;
    }
    c10::impl::GenericDict CADModel::attribute_values() const
    {
        auto fields=detail::dictionary();
        auto parts=detail::dictionary();
        for (const auto &[name,history]:this->m_parts) parts.insert(name,history->_serialize());
        fields.insert("parts",detail::tagged(parts,"dict"));
        if (this->m_mesh_size) fields.insert("mesh_size",_serialize_obj(*this->m_mesh_size));
        return fields;
    }

    std::shared_ptr<Serializable> restore_cad(const std::string &p_name,const c10::impl::GenericDict &p_fields)
    {
        const auto value=[&](const char *key){return Serializable::_deserialize_obj(p_fields.at(key));};
        const auto text=[&](const char *key){return value(key).toStringRef();};
        const auto number=[&](const char *key){return value(key).toScalar().toDouble();};
        const auto size=[&]()->std::optional<double>{
            if (!p_fields.contains("mesh_size") || value("mesh_size").isNone()) return {};
            return number("mesh_size");
        };
        const auto child=[]<class T>(const c10::IValue &item){
            auto obj=std::dynamic_pointer_cast<T>(Serializable::_deserialize(item));
            if (!obj) throw std::invalid_argument("Unexpected CAD archive object type.");
            return obj;
        };
        if (p_name==CADModel::m_archive_name.data())
        {
            auto model=std::make_shared<CADModel>();
            const auto parts=value("parts").toGenericDict();
            for(const auto &item:parts) model->add_part(item.key().toStringRef(),child.template operator()<CADHistory>(item.value()));
            model->m_mesh_size=size();
            return model;
        }
        if(p_name==CADHistory::m_archive_name.data())
        {
            auto history=std::make_shared<CADHistory>();
            const auto operations=value("operations").toList();
            for(const auto &op:operations) history->add(child.template operator()<CADOperation>(op));
            if(p_fields.contains("sets"))
            {
                const auto sets=value("sets").toList();
                for(const auto &item:sets) history->add_set(*child.template operator()<CADSetDefinition>(item));
            }
            if(p_fields.contains("exterior_surface")) history->m_exterior_surface=text("exterior_surface");
            history->m_mesh_size=size();
            return history;
        }
        if(p_name==CADSetDefinition::m_archive_name.data()) return std::make_shared<CADSetDefinition>(text("name"),text("kind"),text("selector"));
        if (p_name == Box::m_archive_name.data()) return std::make_shared<Box>(text("id"), number("x"), number("y"), number("z"), number("dx"), number("dy"), number("dz"));
        if (p_name == Wedge::m_archive_name.data()) return std::make_shared<Wedge>(text("id"), number("x"), number("y"), number("z"), number("dx"), number("dy"), number("dz"), number("ltx"));
        if (p_name == Cylinder::m_archive_name.data()) return std::make_shared<Cylinder>(text("id"), number("x"), number("y"), number("z"), number("dx"), number("dy"), number("dz"), number("radius"));
        if (p_name == Sphere::m_archive_name.data()) return std::make_shared<Sphere>(text("id"), number("x"), number("y"), number("z"), number("radius"));
        if (p_name == Cone::m_archive_name.data()) return std::make_shared<Cone>(text("id"), number("x"), number("y"), number("z"), number("dx"), number("dy"), number("dz"), number("radius1"), number("radius2"));
        if (p_name == Torus::m_archive_name.data()) return std::make_shared<Torus>(text("id"), number("x"), number("y"), number("z"), number("major_radius"), number("minor_radius"));
        if (p_name == StepImport::m_archive_name.data()) return std::make_shared<StepImport>(text("id"), text("filename"), text("data"));
        if (p_name == Fuse::m_archive_name.data()) return std::make_shared<Fuse>(text("id"), text("object_id"), text("tool_id"));
        if (p_name == Cut::m_archive_name.data()) return std::make_shared<Cut>(text("id"), text("object_id"), text("tool_id"));
        if (p_name == Intersect::m_archive_name.data()) return std::make_shared<Intersect>(text("id"), text("object_id"), text("tool_id"));
        if (p_name == Fragment::m_archive_name.data()) return std::make_shared<Fragment>(text("id"), text("object_id"), text("tool_id"));
        if (p_name == Translate::m_archive_name.data()) return std::make_shared<Translate>(text("id"), text("input_id"), number("dx"), number("dy"), number("dz"));
        if (p_name == Rotate::m_archive_name.data()) return std::make_shared<Rotate>(text("id"), text("input_id"), number("x"), number("y"), number("z"), number("ax"), number("ay"), number("az"), number("angle"));
        if (p_name == Dilate::m_archive_name.data()) return std::make_shared<Dilate>(text("id"), text("input_id"), number("x"), number("y"), number("z"), number("sx"), number("sy"), number("sz"));
        if (p_name == Mirror::m_archive_name.data()) return std::make_shared<Mirror>(text("id"), text("input_id"), number("a"), number("b"), number("c"), number("d"));
        throw std::invalid_argument("Unknown CAD archive type: "+p_name);
    }
}
