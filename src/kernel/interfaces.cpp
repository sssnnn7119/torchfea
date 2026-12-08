#include "interfaces.h"

#include "detail/registered_names.h"
#include "detail/serialization.h"
#include "model/elements/elements.h"
#include "controller.h"
#include "model/assembly.h"
#include "model/boundarys/base.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/base.h"
#include "model/constraints/couple.h"
#include "model/elements/base.h"
#include "model/elements/dimension3/c3d10.h"
#include "model/elements/dimension3/c3d15.h"
#include "model/elements/dimension3/c3d20.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/c3d6.h"
#include "model/elements/dimension3/c3d8.h"
#include "model/elements/dimension3/element_3d.h"
#include "model/elements/materials/arruda_boyce.h"
#include "model/elements/materials/base.h"
#include "model/elements/materials/gent.h"
#include "model/elements/materials/invariant_hyperelastic.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/elements/materials/neo_hookean.h"
#include "model/elements/materials/neo_hookean_lnj.h"
#include "model/elements/materials/ogden.h"
#include "model/elements/materials/yeoh.h"
#include "model/instance.h"
#include "model/loads/base.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/contact.h"
#include "model/loads/contact_base.h"
#include "model/loads/contact_self.h"
#include "model/loads/continuous_load.h"
#include "model/loads/moment.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/penalty_joint.h"
#include "model/loads/pressure.h"
#include "model/loads/single_dof_joint.h"
#include "model/loads/spherical_joint.h"
#include "model/loads/spring_rp_point.h"
#include "model/loads/spring_rp_rp.h"
#include "model/obj_base.h"
#include "model/part.h"
#include "model/reference_point.h"
#include "model/surfaces.h"
#include "model/work_condition.h"
#include "solver/base_solver.h"
#include "solver/static/solver.h"

#include <typeindex>

namespace torchfea
{
    namespace
    {
        const std::map<std::type_index, std::string> class_names{
            {typeid(Serializable), "Serializable"},
            {typeid(FEAController), "Serializable.FEAController"},
            {typeid(BaseSolver), "Serializable.BaseSolver"},
            {typeid(StaticImplicitSolver), "Serializable.BaseSolver.StaticImplicitSolver"},
            {typeid(Assembly), "Serializable.Assembly"},
            {typeid(Part), "Serializable.Part"},
            {typeid(Surfaces), "Serializable._Surfaces"},
            {typeid(BaseElement), "Serializable.BaseElement"},
            {typeid(Element_3D), "Serializable.BaseElement.Element_3D"},
            {typeid(C3D4), "Serializable.BaseElement.Element_3D.C3D4"},
            {typeid(Materials_Base), "Serializable.Materials_Base"},
            {typeid(LinearElastic), "Serializable.Materials_Base.LinearElastic"},
            {typeid(BaseObj), "Serializable.BaseObj"},
            {typeid(Instance), "Serializable.BaseObj.Instance"},
            {typeid(ReferencePoint), "Serializable.BaseObj.ReferencePoint"},
            {typeid(BaseConstraint), "Serializable.BaseObj.BaseConstraint"},
            {typeid(Couple), "Serializable.BaseObj.BaseConstraint.Couple"},
            {typeid(BaseBoundary), "Serializable.BaseObj.BaseBoundary"},
            {typeid(Boundary_Condition), "Serializable.BaseObj.BaseBoundary.Boundary_Condition"},
            {typeid(Boundary_Condition_RP), "Serializable.BaseObj.BaseBoundary.Boundary_Condition_RP"},
            {typeid(BaseLoad), "Serializable.BaseObj.BaseLoad"},
            {typeid(ContinuousLoad), "Serializable.BaseObj.BaseLoad.ContinuousLoad"},
            {typeid(Concentrate_Force), "Serializable.BaseObj.BaseLoad.ContinuousLoad.Concentrate_Force"},
            {typeid(Pressure), "Serializable.BaseObj.BaseLoad.ContinuousLoad.Pressure"},
            {typeid(BodyForce), "Serializable.BaseObj.BaseLoad.ContinuousLoad.BodyForce"},
            {typeid(Penalty_DoF), "Serializable.BaseObj.BaseLoad.ContinuousLoad.Penalty_DoF"},
            {typeid(Moment), "Serializable.BaseObj.BaseLoad.ContinuousLoad.Moment"},
            {typeid(Spring_RP_RP), "Serializable.BaseObj.BaseLoad.Spring_RP_RP"},
            {typeid(Spring_RP_Point), "Serializable.BaseObj.BaseLoad.Spring_RP_Point"},
            {typeid(PenaltyJoint), "Serializable.BaseObj.BaseLoad._PenaltyJoint"},
            {typeid(SphericalJoint), "Serializable.BaseObj.BaseLoad._PenaltyJoint.SphericalJoint"},
            {typeid(SingleDoFJoint), "Serializable.BaseObj.BaseLoad._PenaltyJoint.SingleDoFJoint"},
            {typeid(ContactBase), "Serializable.BaseObj.BaseLoad.ContactBase"},
            {typeid(Contact), "Serializable.BaseObj.BaseLoad.ContactBase.Contact"},
            {typeid(ContactSelf), "Serializable.BaseObj.BaseLoad.ContactBase.ContactSelf"},
            {typeid(NeoHookean), "Serializable.Materials_Base.NeoHookean"},
            {typeid(NeoHookeanLnJ), "Serializable.Materials_Base.NeoHookean.NeoHookeanLnJ"},
            {typeid(InvariantHyperelastic), "Serializable.Materials_Base._InvariantHyperelastic"},
            {typeid(Ogden), "Serializable.Materials_Base._InvariantHyperelastic.Ogden"},
            {typeid(Gent), "Serializable.Materials_Base._InvariantHyperelastic.Gent"},
            {typeid(MooneyRivlin), "Serializable.Materials_Base._InvariantHyperelastic.MooneyRivlin"},
            {typeid(Yeoh), "Serializable.Materials_Base._InvariantHyperelastic.Yeoh"},
            {typeid(ArrudaBoyce), "Serializable.Materials_Base._InvariantHyperelastic.ArrudaBoyce"},
            {typeid(C3D6), "Serializable.BaseElement.Element_3D.C3D6"},
            {typeid(C3D8), "Serializable.BaseElement.Element_3D.C3D8"},
            {typeid(C3D10), "Serializable.BaseElement.Element_3D.C3D10"},
            {typeid(C3D15), "Serializable.BaseElement.Element_3D.C3D15"},
            {typeid(C3D20), "Serializable.BaseElement.Element_3D.C3D20"},
            {typeid(WorkCondition), "Serializable.WorkCondition"},
        };

        c10::IValue ndarray(const torch::Tensor &p_value)
        {
            return detail::tagged(p_value.detach().cpu(), "ndarray");
        }
        template <class T>
        c10::IValue objects(const std::map<std::string, std::shared_ptr<T>> &p_items,
                            const std::vector<std::string> &p_order = {})
        {
            auto values = detail::dictionary();
            for (const auto &name : detail::registered_names(p_items, p_order))
            {
                values.insert(name, p_items.at(name)->_serialize());
            }
            return detail::tagged(values, "dict");
        }
        c10::IValue arrays(const std::map<std::string, torch::Tensor> &p_items,
                           const std::vector<std::string> &p_order = {})
        {
            auto values = detail::dictionary();
            for (const auto &name : detail::registered_names(p_items, p_order))
            {
                values.insert(name, ndarray(p_items.at(name)));
            }
            return detail::tagged(values, "dict");
        }
        c10::IValue flags(const std::map<std::string, std::optional<bool>> &p_items)
        {
            auto values = detail::dictionary();
            for (const auto &[name, enabled] : p_items)
            {
                values.insert(name,
                              Serializable::_serialize_obj(enabled ? c10::IValue(*enabled) : c10::IValue{}));
            }
            return detail::tagged(values, "dict");
        }
    } // namespace
    std::string Serializable::_get_obj_name() const
    {
        const auto name = class_names.find(typeid(*this));
        if (name == class_names.end())
        {
            throw std::invalid_argument("Unregistered native model class.");
        }
        return name->second;
    }

    const c10::impl::GenericDict &Serializable::_subclass_source_code()
    {
        static const auto codes = [] {
            auto source_code = detail::dictionary();
#include "model_sources.inc"
            return source_code;
        }();
        return codes;
    }
    std::string Serializable::_get_source_code() const
    {
        return Serializable::_subclass_source_code().at(this->_get_obj_name()).toStringRef();
    }
    c10::IValue Serializable::_serialize_obj(const c10::IValue &p_obj)
    {
        if (p_obj.isTensor())
        {
            auto obj_np = p_obj.toTensor().detach().cpu();
            if (obj_np.scalar_type() == torch::kDouble || obj_np.scalar_type() == torch::kFloat)
            {
                obj_np = obj_np.to(torch::kFloat);
            }
            else if (obj_np.scalar_type() == torch::kLong)
            {
                obj_np = obj_np.to(torch::kInt);
            }
            return detail::tagged(obj_np, "Tensor");
        }
        if (p_obj.isInt())
        {
            return detail::tagged(p_obj, "int");
        }
        if (p_obj.isDouble())
        {
            return detail::tagged(p_obj, "float");
        }
        if (p_obj.isString())
        {
            return detail::tagged(p_obj, "str");
        }
        if (p_obj.isBool())
        {
            return detail::tagged(p_obj, "bool");
        }
        if (p_obj.isNone())
        {
            return detail::tagged({}, "NoneType");
        }
        if (p_obj.isList() || p_obj.isTuple())
        {
            auto values = detail::list();
            const auto items = p_obj.isList() ? p_obj.toList().vec() : p_obj.toTupleRef().elements().vec();
            for (const auto &item : items)
            {
                values.push_back(_serialize_obj(item));
            }
            return detail::tagged(values, p_obj.isList() ? "list" : "tuple");
        }
        if (p_obj.isGenericDict())
        {
            auto values = detail::dictionary();
            for (const auto &item : p_obj.toGenericDict())
            {
                values.insert(item.key(), _serialize_obj(item.value()));
            }
            return detail::tagged(values, "dict");
        }
        throw std::invalid_argument("Unsupported persistent model attribute.");
    }

    c10::impl::GenericDict Serializable::attribute_values() const
    {
        auto fields = detail::dictionary();
        const auto put = [&fields](const std::string &p_key, const c10::IValue &p_value) {
            fields.insert_or_assign(p_key, Serializable::_serialize_obj(p_value));
        };
        const auto tensor = [&put](const std::string &p_key, const torch::Tensor &p_value) {
            put(p_key, p_value.defined() ? c10::IValue(p_value) : c10::IValue{});
        };
        const auto excluded = [&fields](std::initializer_list<const char *> p_keys) {
            for (const auto key : p_keys)
            {
                fields.insert_or_assign(key, c10::IValue{});
            }
        };
        if (const auto *obj = dynamic_cast<const BaseObj *>(this))
        {
            if (dynamic_cast<const ReferencePoint *>(this))
            {
                put("_RGC_requirements", 6);
            }
            else
            {
                put("_RGC_requirements", obj->m_RGC_requirements);
            }
            excluded({"_RGC_index", "_index_start", "_assembly"});
            const bool selected =
                dynamic_cast<const Couple *>(this) || dynamic_cast<const Pressure *>(this) ||
                dynamic_cast<const Penalty_DoF *>(this) || dynamic_cast<const PenaltyJoint *>(this) ||
                dynamic_cast<const ContactBase *>(this);
            if (selected)
            {
                excluded({"enabled"});
            }
            else
            {
                put("enabled", obj->m_enabled ? c10::IValue(*obj->m_enabled) : c10::IValue{});
            }
        }
        if (const auto *load = dynamic_cast<const BaseLoad *>(this))
        {
            excluded({"_indices_matrix", "_index_matrix_coalesce"});
            tensor("_parameters", load->m_parameters);
            if (dynamic_cast<const ContinuousLoad *>(this))
            {
                excluded({"_continuation_factor"});
            }
        }
        if (const auto *obj = dynamic_cast<const FEAController *>(this))
        {
            fields.insert("assembly", obj->m_assembly ? obj->m_assembly->_serialize() : _serialize_obj({}));
            if (obj->m_cad.isNone())
            {
                auto cad = detail::dictionary();
                cad.insert("parts", detail::tagged(detail::dictionary(), "dict"));
                fields.insert("cad", detail::tagged(cad, "Serializable.CADModel"));
            }
            else
            {
                fields.insert("cad", obj->m_cad);
            }
            fields.insert("solver", obj->m_solver ? obj->m_solver->_serialize() : _serialize_obj({}));
            excluded({"_model_hash"});
        }
        else if (const auto *obj = dynamic_cast<const Assembly *>(this))
        {
            excluded({"device"});
            fields.insert("_parts", objects(obj->m_parts));
            fields.insert("_instances", objects(obj->m_instances));
            fields.insert("_surfaces", detail::tagged(detail::dictionary(), "dict"));
            fields.insert("_reference_points", objects(obj->m_reference_points));
            fields.insert("_loads", objects(obj->m_loads));
            fields.insert("_constraints", objects(obj->m_constraints));
            fields.insert("_boundarys", objects(obj->m_boundarys));
            excluded({"_instances_enabled", "_loads_enabled", "_constraints_forward", "_constraints_backward",
                      "_boundarys_enabled", "_GC_list_indexStart", "_RGC_list_indexStart"});
        }
        else if (const auto *obj = dynamic_cast<const Part *>(this))
        {
            tensor("nodes", obj->m_nodes);
            fields.insert("elems", objects(obj->m_elems, obj->m_element_order));
            fields.insert("set_nodes", arrays(obj->m_set_nodes, obj->m_node_set_order));
            fields.insert("set_elements", arrays(obj->m_set_elements, obj->m_element_set_order));
            fields.insert("surfaces", obj->m_surfaces._serialize());
            put("exterior_surface", obj->m_exterior_surface);
            excluded({"mass_matrix_indices", "mass_matrix_values"});
            auto mid_pt_idxmap = detail::dictionary();
            for (const auto &[edge, idx] : obj->m_mid_pt_idxmap)
            {
                mid_pt_idxmap.insert(detail::dictionary_key(c10::ivalue::Tuple::create({edge.first, edge.second})), idx);
            }
            put("mid_pt_idxmap", mid_pt_idxmap);
            excluded({"mid_pt_idxmap_torch"});
        }
        else if (const auto *obj = dynamic_cast<const Surfaces *>(this))
        {
            auto surface_dict = detail::dictionary();
            for (const auto &key : obj->keys())
            {
                auto faces = detail::list();
                for (const auto &[ids, side] : (*obj)[key])
                {
                    auto pair = detail::list();
                    pair.push_back(ndarray(ids));
                    pair.push_back(_serialize_obj(side));
                    faces.push_back(detail::tagged(pair, "tuple"));
                }
                surface_dict.insert(key, detail::tagged(faces, "list"));
            }
            fields.insert("_surface_dict", detail::tagged(surface_dict, "dict"));
            excluded({"_surface_elements", "_initialized"});
        }
        else if (const auto *obj = dynamic_cast<const BaseElement *>(this))
        {
            tensor("_elems_index", obj->m_elems_index);
            tensor("_elems", obj->m_elems);
            fields.insert("materials", objects(obj->m_materials, obj->m_material_order));
            fields.insert("material_element_indices", arrays(obj->m_material_element_indices));
            tensor("_density", obj->density());
            excluded({"_index_matrix_coalesce"});
        }
        else if (const auto *obj = dynamic_cast<const WorkCondition *>(this))
        {
            auto load_info = detail::dictionary();
            for (const auto &[name, info] : obj->m_load_info)
            {
                load_info.insert(name, info.defined() ? _serialize_obj(info) : _serialize_obj({}));
            }
            fields.insert("load_info", detail::tagged(load_info, "dict"));
            fields.insert("ins_enabled", flags(obj->m_ins_enabled));
            fields.insert("load_enabled", flags(obj->m_load_enabled));
            fields.insert("constraint_enabled", flags(obj->m_constraint_enabled));
            fields.insert("boundary_enabled", flags(obj->m_boundary_enabled));
        }
        else if (const auto *obj = dynamic_cast<const Instance *>(this))
        {
            put("part_name", obj->m_part_name);
            excluded({"part"});
            tensor("_translation", obj->m_translation);
            tensor("_rotation", obj->m_rotation);
            tensor("rotation_matrix", obj->m_rotation_matrix);
        }
        else if (const auto *obj = dynamic_cast<const ReferencePoint *>(this))
        {
            tensor("node", obj->m_node);
        }
        else if (const auto *obj = dynamic_cast<const Couple *>(this))
        {
            put("instance_name", obj->m_instance_name);
            put("set_nodes_name", obj->m_set_nodes_name);
            put("rp_name", obj->m_rp_name);
            excluded({"_node_lookup"});
        }
        else if (const auto *obj = dynamic_cast<const Boundary_Condition *>(this))
        {
            put("set_nodes_name", obj->m_set_nodes_name);
            put("instance_name", obj->m_instance_name);
            put("indexDoF", obj->m_indexDoF);
        }
        else if (const auto *obj = dynamic_cast<const Boundary_Condition_RP *>(this))
        {
            put("rp_name", obj->m_rp_name);
            put("indexDoF", obj->m_indexDoF);
        }
        else if (const auto *obj = dynamic_cast<const Concentrate_Force *>(this))
        {
            put("rp_name", obj->m_rp_name);
            excluded({"rp_index"});
        }
        else if (const auto *obj = dynamic_cast<const Moment *>(this))
        {
            put("rp_name", obj->m_rp_name);
            excluded({"rp_index"});
        }
        else if (const auto *obj = dynamic_cast<const Pressure *>(this))
        {
            put("surface_set", obj->m_surface_set);
            put("instance_name", obj->m_instance_name);
        }
        else if (const auto *obj = dynamic_cast<const BodyForce *>(this))
        {
            put("_element_name", obj->m_element_name);
            put("_instance_name", obj->m_instance_name);
        }
        else if (const auto *obj = dynamic_cast<const Penalty_DoF *>(this))
        {
            put("obj_name", obj->m_obj_name);
            put("s", obj->m_s);
            put("obj_type", obj->m_obj_type);
            excluded({"_indices_force"});
            excluded({"_rgc_list_index"});
            excluded({"_rgc_local_flat_index"});
            excluded({"_global_s"});
        }
        else if (const auto *obj = dynamic_cast<const Spring_RP_RP *>(this))
        {
            put("rp_name1", obj->m_rp_name1);
            put("rp_name2", obj->m_rp_name2);
        }
        else if (const auto *obj = dynamic_cast<const Spring_RP_Point *>(this))
        {
            put("rp_name", obj->m_rp_name);
            tensor("point", obj->m_point);
            tensor("k", obj->m_k);
            tensor("rest_length", obj->m_rest_length);
            excluded({"_rp_index"});
            excluded({"_idx_tr"});
        }
        else if (const auto *obj = dynamic_cast<const PenaltyJoint *>(this))
        {
            put("rp_name1", obj->m_rp_name1);
            put("rp_name2", obj->m_rp_name2);
            excluded({"_rp_index1"});
            excluded({"_rp_index2"});
            excluded({"_node1"});
            excluded({"_node2"});
        }
        else if (const auto *obj = dynamic_cast<const ContactSelf *>(this))
        {
            put("mesh_size", obj->m_mesh_size);
            put("pair_batch_size", obj->m_pair_batch_size);
            put("_ignore_min_normal", obj->m_ignore_min_normal);
            put("_ignore_max_normal", obj->m_ignore_max_normal);
            put("_initial_detact_ratio", obj->m_initial_detact_ratio);
            put("surface_name", obj->m_surface_name);
            put("instance_name", obj->m_instance_name);
            excluded({"surface_name1"});
            excluded({"surface_name2"});
            excluded({"instance_name1"});
            excluded({"instance_name2"});
            excluded({"is_self_contact"});
        }
        else if (const auto *obj = dynamic_cast<const Contact *>(this))
        {
            put("mesh_size", obj->m_mesh_size);
            put("pair_batch_size", obj->m_pair_batch_size);
            put("surface_name1", obj->m_surface_name1);
            put("surface_name2", obj->m_surface_name2);
            put("instance_name1", obj->m_instance_name1);
            put("instance_name2", obj->m_instance_name2);
            excluded({"is_self_contact"});
        }
        else if (const auto *obj = dynamic_cast<const LinearElastic *>(this))
        {
            put("type", obj->m_type);
            tensor("E", obj->m_E);
            tensor("nu", obj->m_nu);
            tensor("lambda_", obj->m_lambda_);
            tensor("mu", obj->m_mu);
        }
        else if (const auto *obj = dynamic_cast<const NeoHookean *>(this))
        {
            put("type", obj->m_type);
            tensor("_mu", obj->mu());
            tensor("_kappa", obj->kappa());
        }
        else if (const auto *obj = dynamic_cast<const Ogden *>(this))
        {
            tensor("mu", obj->m_mu);
            tensor("alpha", obj->m_alpha);
            tensor("kappa", obj->m_kappa);
        }
        else if (const auto *obj = dynamic_cast<const Gent *>(this))
        {
            tensor("mu", obj->m_mu);
            tensor("Jm", obj->m_Jm);
            tensor("kappa", obj->m_kappa);
        }
        else if (const auto *obj = dynamic_cast<const Yeoh *>(this))
        {
            tensor("c1", obj->m_c1);
            tensor("c2", obj->m_c2);
            tensor("c3", obj->m_c3);
            tensor("kappa", obj->m_kappa);
        }
        else if (const auto *obj = dynamic_cast<const MooneyRivlin *>(this))
        {
            tensor("c10", obj->m_c10);
            tensor("c01", obj->m_c01);
            tensor("kappa", obj->m_kappa);
        }
        else if (const auto *obj = dynamic_cast<const ArrudaBoyce *>(this))
        {
            tensor("mu", obj->m_mu);
            tensor("N", obj->m_N);
            tensor("kappa", obj->m_kappa);
        }
        else if (const auto *obj = dynamic_cast<const StaticImplicitSolver *>(this))
        {
            put("maximum_iteration", obj->m_maximum_iteration);
            excluded({"_iter_now"});
            put("_maximum_step_length", obj->m_maximum_step_length);
            put("tol_error", obj->m_tol_error);
            excluded({"_StaticImplicitSolver__low_alpha_count"});
            put("initial_increment", obj->m_initial_increment);
            put("maximum_increment", obj->m_maximum_increment);
            put("minimum_increment", obj->m_minimum_increment);
            put("cutback_factor", obj->m_cutback_factor);
            put("growth_factor", obj->m_growth_factor);
            put("maximum_cutbacks", obj->m_maximum_cutbacks);
        }
        return fields;
    }

    std::vector<std::string> Serializable::serialized_attributes() const
    {
        std::vector<std::string> names;
        for (const auto &item : this->attribute_values())
        {
            if (!item.value().isNone())
            {
                names.push_back(item.key().toStringRef());
            }
        }
        return names;
    }
    c10::IValue Serializable::_serialize() const
    {
        auto serialized_data = this->attribute_values();
        for (const auto &item : serialized_data)
        {
            if (item.value().isNone())
            {
                item.setValue(_serialize_obj({}));
            }
        }
        return detail::tagged(serialized_data, this->_get_obj_name());
    }

    c10::IValue Serializable::_deserialize_obj(const c10::IValue &p_data)
    {
        if (p_data.isNone())
        {
            return {};
        }
        const auto &value = detail::payload(p_data);
        const auto &type_name = detail::tag(p_data);
        if (type_name == "Tensor")
        {
            auto data_now = value.toTensor();
            if (data_now.scalar_type() == torch::kDouble || data_now.scalar_type() == torch::kFloat)
            {
                data_now = data_now.to(c10::get_default_dtype_as_scalartype());
            }
            return data_now;
        }
        if (type_name == "int" || type_name == "float" || type_name == "str" || type_name == "bool" ||
            type_name == "NoneType" || type_name == "ndarray")
        {
            return value;
        }
        if (type_name == "list" || type_name == "tuple")
        {
            auto values = detail::list();
            for (const auto &item : value.toListRef())
            {
                values.push_back(_deserialize_obj(item));
            }
            return values;
        }
        if (type_name == "dict")
        {
            auto values = detail::dictionary();
            for (const auto &item : value.toGenericDict())
            {
                values.insert(item.key(), _deserialize_obj(item.value()));
            }
            return values;
        }
        // Concrete native objects are materialized by _deserialize at the owning field.
        if (type_name.starts_with("Serializable."))
        {
            return p_data;
        }
        throw std::invalid_argument("Unknown serialized type '" + type_name + "'.");
    }

    std::shared_ptr<Serializable> Serializable::_deserialize(const c10::IValue &p_data)
    {
        const auto serialized_data = detail::payload(p_data).toGenericDict();
        const auto &class_name = detail::tag(p_data);
        if (std::none_of(class_names.begin(), class_names.end(),
                         [&](const auto &p_item) { return p_item.second == class_name; }))
        {
            throw std::invalid_argument("Unknown class name '" + class_name + "' during deserialization.");
        }
        const auto name = class_name.substr(class_name.rfind('.') + 1);
        const auto value = [&](const std::string &p_key) {
            return serialized_data.contains(p_key) ? _deserialize_obj(serialized_data.at(p_key))
                                                   : c10::IValue{};
        };
        const auto tensor = [&](const std::string &p_key) {
            const auto v = value(p_key);
            return v.isNone() ? torch::Tensor{} : v.toTensor();
        };
        const auto string = [&](const std::string &p_key) { return value(p_key).toStringRef(); };
        const auto integer = [&](const std::string &p_key, int64_t p_default = 0) {
            return serialized_data.contains(p_key) ? value(p_key).toInt() : p_default;
        };
        const auto number = [&](const std::string &p_key, double p_default = 0.) {
            return serialized_data.contains(p_key) ? value(p_key).toScalar().toDouble() : p_default;
        };
        const auto index_list = [](const c10::IValue &p_value) {
            std::vector<int64_t> values;
            for (const auto &item : p_value.toListRef())
            {
                values.push_back(item.toInt());
            }
            return values;
        };
        const auto obj = [&]<class T>(const c10::IValue &p_field) {
            if (detail::tag(p_field) == "NoneType")
            {
                return std::shared_ptr<T>{};
            }
            auto instance = std::dynamic_pointer_cast<T>(_deserialize(p_field));
            if (!instance)
            {
                throw std::invalid_argument("Model archive contains an incompatible object type.");
            }
            return instance;
        };
        std::shared_ptr<Serializable> result;
        if (name == "FEAController")
        {
            auto controller = std::make_shared<FEAController>();
            controller->m_assembly = obj.template operator()<Assembly>(serialized_data.at("assembly"));
            if (serialized_data.contains("cad"))
            {
                controller->m_cad = serialized_data.at("cad");
            }
            controller->m_solver = obj.template operator()<BaseSolver>(serialized_data.at("solver"));
            result = controller;
        }
        else if (name == "Assembly")
        {
            auto assembly = std::make_shared<Assembly>();
            const auto restore = [&]<class T>(const std::string &p_key,
                                              std::map<std::string, std::shared_ptr<T>> &p_registry) {
                const auto registry = detail::payload(serialized_data.at(p_key)).toGenericDict();
                for (const auto &item : registry)
                {
                    p_registry.emplace(item.key().toStringRef(), obj.template operator()<T>(item.value()));
                }
            };
            restore("_parts", assembly->m_parts);
            restore("_instances", assembly->m_instances);
            restore("_reference_points", assembly->m_reference_points);
            restore("_loads", assembly->m_loads);
            restore("_constraints", assembly->m_constraints);
            restore("_boundarys", assembly->m_boundarys);
            result = assembly;
        }
        else if (name == "Part")
        {
            auto part = std::make_shared<Part>(tensor("nodes"));
            for (const auto &item : detail::payload(serialized_data.at("elems")).toGenericDict())
            {
                part->add_element(obj.template operator()<BaseElement>(item.value()),
                                  item.key().toStringRef());
            }
            for (const auto &item : value("set_nodes").toGenericDict())
            {
                part->add_node_set(item.key().toStringRef(), item.value().toTensor());
            }
            if (serialized_data.contains("set_elements"))
            {
                for (const auto &item : value("set_elements").toGenericDict())
                {
                    part->add_element_set(item.key().toStringRef(), item.value().toTensor());
                }
            }
            part->m_surfaces = *obj.template operator()<Surfaces>(serialized_data.at("surfaces"));
            if (serialized_data.contains("exterior_surface"))
            {
                part->m_exterior_surface = string("exterior_surface");
            }
            if (serialized_data.contains("mid_pt_idxmap"))
            {
                for (const auto &item : value("mid_pt_idxmap").toGenericDict())
                {
                    const auto key = detail::python_key(item.key());
                    const auto &edge = key.toTupleRef().elements();
                    part->m_mid_pt_idxmap.emplace(std::pair{edge.at(0).toInt(), edge.at(1).toInt()},
                                                  item.value().toInt());
                }
            }
            result = part;
        }
        else if (name == "_Surfaces")
        {
            auto surfaces = std::make_shared<Surfaces>();
            for (const auto &item : value("_surface_dict").toGenericDict())
            {
                std::vector<std::pair<torch::Tensor, int64_t>> faces;
                for (const auto &face : item.value().toListRef())
                {
                    const auto pair = face.toList();
                    const auto ids = pair.get(0);
                    const auto labels = ids.isTensor() ? ids.toTensor()
                                        : ids.isInt()  ? torch::tensor({ids.toInt()}, torch::kLong)
                                                       : torch::tensor(index_list(ids), torch::kLong);
                    faces.emplace_back(labels, pair.get(1).toInt());
                }
                surfaces->setitem(item.key().toStringRef(), std::move(faces));
            }
            result = surfaces;
        }
        else if (class_name.starts_with("Serializable.BaseElement.Element_3D."))
        {
            auto element = initialize_element(name, tensor("_elems_index"), tensor("_elems"));
            for (const auto &item : detail::payload(serialized_data.at("materials")).toGenericDict())
            {
                element->set_materials(obj.template operator()<Materials_Base>(item.value()),
                                       item.key().toStringRef());
            }
            if (serialized_data.contains("material_element_indices"))
            {
                for (const auto &item : value("material_element_indices").toGenericDict())
                {
                    element->m_material_element_indices.emplace(item.key().toStringRef(),
                                                                item.value().toTensor());
                }
            }
            element->density(tensor("_density"));
            result = element;
        }
        else if (name == "WorkCondition")
        {
            auto condition = std::make_shared<WorkCondition>();
            for (const auto &item : value("load_info").toGenericDict())
            {
                condition->m_load_info.emplace(item.key().toStringRef(), item.value().isNone()
                                                                             ? torch::Tensor{}
                                                                             : item.value().toTensor());
            }
            const auto restore = [&](const std::string &p_key,
                                     std::map<std::string, std::optional<bool>> &p_items) {
                for (const auto &item : value(p_key).toGenericDict())
                {
                    p_items.emplace(item.key().toStringRef(), item.value().isNone()
                                                                  ? std::nullopt
                                                                  : std::optional(item.value().toBool()));
                }
            };
            restore("ins_enabled", condition->m_ins_enabled);
            restore("load_enabled", condition->m_load_enabled);
            restore("constraint_enabled", condition->m_constraint_enabled);
            restore("boundary_enabled", condition->m_boundary_enabled);
            result = condition;
        }
        else if (name == "StaticImplicitSolver")
        {
            result = StaticImplicitSolver::_deserialize(p_data);
        }
        else if (name == "Instance")
        {
            auto instance =
                std::make_shared<Instance>(string("part_name"), tensor("_translation"), tensor("_rotation"));
            instance->m_rotation_matrix = tensor("rotation_matrix");
            result = instance;
        }
        else if (name == "ReferencePoint")
        {
            result = std::make_shared<ReferencePoint>(tensor("node"));
        }
        else if (name == "Couple")
        {
            result = std::make_shared<Couple>(string("instance_name"), string("set_nodes_name"),
                                              string("rp_name"));
        }
        else if (name == "Boundary_Condition")
        {
            result = std::make_shared<Boundary_Condition>(string("instance_name"), string("set_nodes_name"),
                                                          index_list(value("indexDoF")));
        }
        else if (name == "Boundary_Condition_RP")
        {
            result =
                std::make_shared<Boundary_Condition_RP>(string("rp_name"), index_list(value("indexDoF")));
        }
        else if (name == "LinearElastic")
        {
            auto mat = std::make_shared<LinearElastic>(tensor("E"), tensor("nu"));
            mat->m_lambda_ = tensor("lambda_");
            mat->m_mu = tensor("mu");
            mat->m_type = integer("type", 2);
            result = mat;
        }
        else if (name == "NeoHookean" || name == "NeoHookeanLnJ")
        {
            std::shared_ptr<NeoHookean> mat;
            if (name == "NeoHookean")
            {
                mat = std::make_shared<NeoHookean>(tensor("_mu"), tensor("_kappa"));
            }
            else
            {
                mat = std::make_shared<NeoHookeanLnJ>(tensor("_mu"), tensor("_kappa"));
            }
            mat->m_type = integer("type", 1);
            result = mat;
        }
        else if (name == "MooneyRivlin")
        {
            result = std::make_shared<MooneyRivlin>(tensor("c10"), tensor("c01"), tensor("kappa"));
        }
        else if (name == "Yeoh")
        {
            result = std::make_shared<Yeoh>(tensor("c1"), tensor("c2"), tensor("c3"), tensor("kappa"));
        }
        else if (name == "Gent")
        {
            result = std::make_shared<Gent>(tensor("mu"), tensor("Jm"), tensor("kappa"));
        }
        else if (name == "ArrudaBoyce")
        {
            result = std::make_shared<ArrudaBoyce>(tensor("mu"), tensor("N"), tensor("kappa"));
        }
        else if (name == "Ogden")
        {
            result = std::make_shared<Ogden>(tensor("mu"), tensor("alpha"), tensor("kappa"));
        }
        else if (class_name.starts_with("Serializable.BaseObj.BaseLoad."))
        {
            const auto parameters = tensor("_parameters");
            const auto parameter = [&](const int64_t p_i) { return parameters[p_i].item<double>(); };
            const auto vector = [](const torch::Tensor &p_tensor) {
                const auto data = p_tensor.to(torch::kCPU, torch::kDouble).reshape({-1}).contiguous();
                const auto *p = static_cast<const double *>(data.const_data_ptr());
                return std::vector<double>(p, p + data.numel());
            };
            if (name == "Concentrate_Force")
            {
                result = std::make_shared<Concentrate_Force>(string("rp_name"), vector(parameters));
            }
            else if (name == "Moment")
            {
                result = std::make_shared<Moment>(string("rp_name"), vector(parameters));
            }
            else if (name == "BodyForce")
            {
                result = std::make_shared<BodyForce>(string("_instance_name"), string("_element_name"),
                                                     vector(parameters));
            }
            else if (name == "Pressure")
            {
                result =
                    std::make_shared<Pressure>(string("instance_name"), string("surface_set"), parameter(0));
            }
            else if (name == "Penalty_DoF")
            {
                result = std::make_shared<Penalty_DoF>(string("obj_name"), integer("s"), parameter(1),
                                                       parameter(0), string("obj_type"));
            }
            else if (name == "Spring_RP_RP")
            {
                result = std::make_shared<Spring_RP_RP>(string("rp_name1"), string("rp_name2"), parameter(0));
            }
            else if (name == "Spring_RP_Point")
            {
                auto spring = std::make_shared<Spring_RP_Point>(string("rp_name"), vector(tensor("point")),
                                                                tensor("k").item<double>());
                spring->m_point = tensor("point");
                spring->m_k = tensor("k");
                spring->m_rest_length = tensor("rest_length");
                result = spring;
            }
            else if (name == "SphericalJoint")
            {
                result = std::make_shared<SphericalJoint>(string("rp_name1"), string("rp_name2"),
                                                          parameters.slice(0, 1, 4), parameter(0));
            }
            else if (name == "SingleDoFJoint")
            {
                result = std::make_shared<SingleDoFJoint>(string("rp_name1"), string("rp_name2"),
                                                          parameters.slice(0, 1, 4),
                                                          parameters.slice(0, 4, 10), parameter(0));
            }
            else if (name == "Contact")
            {
                result = std::make_shared<Contact>(
                    string("instance_name1"), string("instance_name2"), string("surface_name1"),
                    string("surface_name2"), parameter(0), parameter(1), parameter(2), parameter(3),
                    parameter(4), parameter(5), number("mesh_size"), integer("pair_batch_size", 256));
            }
            else if (name == "ContactSelf")
            {
                result = std::make_shared<ContactSelf>(
                    string("instance_name"), string("surface_name"), number("_ignore_min_normal"),
                    number("_ignore_max_normal"), number("_initial_detact_ratio"), parameter(0), parameter(1),
                    parameter(2), parameter(3), parameter(4), parameter(5), number("mesh_size"),
                    integer("pair_batch_size", 256));
            }
            if (auto load = std::dynamic_pointer_cast<BaseLoad>(result))
            {
                load->m_parameters = parameters;
            }
        }
        if (!result)
        {
            throw std::invalid_argument("Cannot restore abstract model class '" + class_name + "'.");
        }
        if (auto base = std::dynamic_pointer_cast<BaseObj>(result))
        {
            const auto enabled = value("enabled");
            base->m_enabled = enabled.isNone() ? std::nullopt : std::optional(enabled.toBool());
            const auto requirements = value("_RGC_requirements");
            if (requirements.isList())
            {
                base->m_RGC_requirements = index_list(requirements);
            }
            else if (requirements.isInt())
            {
                base->m_RGC_requirements = {requirements.toInt()};
            }
        }
        return result;
    }
} // namespace torchfea
