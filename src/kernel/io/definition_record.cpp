#include "io/definition_record.h"
#include "bindings/c_api.h"
#include <torch/library.h>
#include <ATen/ATen.h>
#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>
#include <sstream>

namespace torchfea
{
    namespace
    {
        using Names = std::vector<std::string>;
        using Slots = std::vector<int64_t>;
        using Value = c10::IValue;

        const std::map<std::string, DefinitionSchema> model_classes{
            {"ArrudaBoyce", {{"mu", "N", "kappa"}, {}, {}}},
            {"Assembly", {{}, {"parts", "instances", "loads", "boundaries", "constraints", "reference_points"}, {}}},
            {"BaseBoundary", {{}, {}, {"index_nodes", "_constraint_index"}}},
            {"BaseElement",
             {{"_elems", "_elems_index", "_density", "gaussian_weight", "_indices_force", "_indices_matrix",
               "_index_matrix_coalesce"},
              {},
              {"_indices_matrix", "_indices_force", "_index_matrix_coalesce", "gaussian_weight",
               "shape_function_gaussian"}}},
            {"BaseLoad", {{"_parameter_storage"}, {}, {"_continuation_factor"}}},
            {"BaseObj",
             {{"enabled", "_index_start", "_RGC_requirements", "_RGC_index"},
              {},
              {"_assembly", "_RGC_index", "_index_start"}}},
            {"BaseSolver",
             {{}, {}, {"assembly", "_iter_now", "K_solver", "K_sp", "if_factorized", "__low_alpha_count"}}},
            {"BodyForce", {{"_instance_name", "_element_name"}, {}, {}}},
            {"Boundary_Condition",
             {{"instance_name", "indexDoF", "set_nodes_name", "_constraint_index", "index_nodes"}, {}, {}}},
            {"Boundary_Condition_RP", {{"rp_name", "indexDoF", "_constraint_index"}, {}, {}}},
            {"Concentrate_Force", {{"rp_name"}, {}, {}}},
            {"Contact",
             {{"instance_name1", "instance_name2", "surface_name1", "surface_name2", "mesh_size", "pair_batch_size"},
              {}, {}}},
            {"ContactSelf",
             {{"instance_name", "surface_name", "_ignore_min_normal", "_ignore_max_normal", "_initial_detact_ratio",
               "mesh_size", "pair_batch_size"}, {}, {}}},
            {"ContinuousLoad", {{"_continuation_factor"}, {}, {}}},
            {"Couple",
             {{"rp_name", "instance_name", "set_nodes_name", "_couple_index", "_rp_index", "_indexNodes",
               "_instance_RGC_index", "_node_lookup", "_ref_location"},
              {"instance_name", "set_nodes_name", "rp_name"},
              {"_node_lookup"}}},
            {"DynamicExplicitSolver",
             {{"_time_end", "_time_per_storage", "_next_storage_time", "_deltaT", "GC"}, {}, {}}},
            {"DynamicImplicitSolver",
             {{"_time_end", "_deltaT", "_beta", "_gamma", "maximum_iteration", "tol_error", "GC"}, {}, {}}},
            {"Element_3D",
             {{"_dNW", "shape_function_d0_gaussian", "shape_function_d1_gaussian",
               "shape_function_d2_gaussian"},
              {},
              {"shape_function_d0_gaussian", "shape_function_d1_gaussian", "shape_function_d2_gaussian",
               "_dNW", "_dNdNW"}}},
            {"FEAController", {{}, {"assembly", "solver"}, {}}},
            {"Gent", {{"mu", "Jm", "kappa"}, {}, {}}},
            {"Instance", {{"part_name", "_translation", "_rotation", "rotation_matrix"}, {}, {"part"}}},
            {"LinearElastic", {{"E", "nu", "lambda_", "mu"}, {}, {}}},
            {"Materials_Base", {{"type"}, {}, {}}},
            {"Moment", {{"rp_name"}, {}, {}}},
            {"MooneyRivlin", {{"c10", "c01", "kappa"}, {}, {}}},
            {"NeoHookean", {{"_mu", "_kappa"}, {}, {}}},
            {"Ogden", {{"mu", "alpha", "kappa"}, {}, {}}},
            {"Part",
             {{"nodes", "exterior_surface", "mass_matrix_indices", "mass_matrix_values",
               "mid_pt_idxmap_torch"},
              {},
              {"mass_matrix_indices", "mass_matrix_values", "mid_pt_idxmap_torch", "_gmsh_surface_sets",
               "_gmsh_surface_nodes", "_gmsh_volume_elements", "_gmsh_vertex_nodes"}}},
            {"Penalty_DoF", {{"obj_name", "obj_type", "s"}, {}, {}}},
            {"Pressure",
             {{"instance_name", "surface_set"},
              {"surface_set", "instance_name", "_parameters"},
              {}}},
            {"SingleDoFJoint", {{"rp_name", "rp_name2"}, {}, {}}},
            {"SphericalJoint", {{"rp_name", "rp_name2"}, {}, {}}},
            {"Spring_RP_RP", {{"rp_name", "rp_name2"}, {}, {}}},
            {"Spring_RP_Point", {{"rp_name"}, {}, {}}},
            {"StaticImplicitSolver",
             {{"maximum_iteration", "tol_error", "initial_increment", "maximum_increment",
               "minimum_increment", "maximum_cutbacks", "cutback_factor", "growth_factor", "device"},
              {},
              {"device"}}},
            {"Yeoh", {{"c1", "c2", "c3", "kappa"}, {}, {}}},
        };

        /// Tests membership in a class's short ordered field list.
        bool contains(const Names &p_names, const std::string &p_name)
        {
            return std::find(p_names.begin(), p_names.end(), p_name) != p_names.end();
        }

        /// Appends a field once while preserving archive order.
        void append(Names &p_names, const std::string &p_name)
        {
            if (!contains(p_names, p_name))
                p_names.push_back(p_name);
        }

        /// Selects the fields to emit and those whose actual values must be visited.
        std::pair<Names, Names> record_fields(const DefinitionSchema &p_schema, Names p_available)
        {
            if (p_schema.m_exact_fields)
                p_available = p_schema.m_selected;
            if (p_schema.m_load)
            {
                std::erase(p_available, "_parameter_storage");
                std::erase(p_available, "_index");
                append(p_available, "_parameters");
            }
            Names fields, selected;
            for (const auto &name : p_available)
            {
                if (name.starts_with("__") || contains(fields, name))
                    continue;
                fields.push_back(name);
                if ((p_schema.m_selected.empty() || contains(p_schema.m_selected, name) ||
                     (p_schema.m_base_object && (name == "enabled" || name == "_RGC_requirements")) ||
                     (p_schema.m_load && name == "_parameters")) &&
                    !contains(p_schema.m_excluded, name))
                    selected.push_back(name);
            }
            return {fields, selected};
        }

        /// Exposes the same native policy used by the encoder for property binding and introspection.
        std::tuple<Names, Names, Names> describe_fields(const std::string &p_tag, const Names &p_available,
                                                        const Names &p_selected, const Names &p_excluded)
        {
            const auto schema = definition_schema(p_tag, p_selected, p_excluded);
            auto [fields, selected] = record_fields(schema, p_available);
            return {std::move(fields), std::move(selected), schema.m_native};
        }

        /// Maps load archive keys to their native storage, including keys used by older models.
        c10::Dict<std::string, std::string> native_archive_members(const std::string &p_tag)
        {
            c10::Dict<std::string, std::string> members;
            if (!definition_schema(p_tag).m_load)
                return members;
            std::istringstream lineage(p_tag);
            for (std::string name; std::getline(lineage, name, '.');)
            {
                const auto entry = model_classes.find(name);
                if (entry != model_classes.end())
                    for (const auto &field : entry->second.m_native)
                        members.insert(field, field);
            }
            members.insert("_parameters", "_parameter_storage");
            // Previous bindings archived these Python references as transient placeholders.
            for (const auto *field : {"_assembly", "_element", "surface_element"})
                members.insert(field, "");
            return members;
        }

        /// Reads a callback sequence, including an empty untyped host list.
        template <typename T> std::vector<T> host_list(const Value &p_list)
        {
            std::vector<T> values;
            for (const auto &item : p_list.toListRef())
                values.push_back(item.to<T>());
            return values;
        }

        /// Visits a host value by its call-local slot. The host supplies object access and allocations.
        int64_t visit(int64_t p_slot, bool p_read, bool p_full, bool p_root, size_t p_depth)
        {
            TORCH_CHECK_VALUE(p_depth < 512, "Model record nesting exceeds the supported depth");
            const auto description =
                host_callback(TORCHFEA_RECORD_DESCRIBE, c10::ivalue::Tuple::create({p_slot, p_root}))
                    .toTuple();
            const auto &node = description->elements();
            TORCH_CHECK_VALUE(node.size() == 3, "Expected a record tag, payload and child slots");
            const auto &tag = node[0].toStringRef();
            if (tag == "$ready")
                return node[1].toInt();
            Names fields;
            Slots children;
            Value payload = node[1];
            if (payload.isTuple())
            {
                const auto &details = payload.toTupleRef().elements();
                TORCH_CHECK_VALUE(details.size() == 3, "Expected field names and class overrides");
                const auto available = host_list<std::string>(details[0]);
                const auto schema = definition_schema(tag, host_list<std::string>(details[1]),
                                                      host_list<std::string>(details[2]));
                auto [names, selected] = record_fields(schema, available);
                if (p_read)
                {
                    // Archived transient placeholders are restored. Exact schemas ignore unrelated legacy
                    // fields.
                    for (const auto &name : names)
                        if (contains(available, name))
                            fields.push_back(name);
                    selected = fields;
                }
                else
                    fields = std::move(names);
                const auto values =
                    host_callback(TORCHFEA_RECORD_FIELDS, c10::ivalue::Tuple::create({p_slot, selected}))
                        .toTuple();
                const auto &items = values->elements();
                TORCH_CHECK_VALUE(items.size() == 2, "Expected field slots and codec flag");
                const auto slots = host_list<int64_t>(items[0]);
                TORCH_CHECK_VALUE(slots.size() == selected.size(), "Incomplete model record");
                size_t next = 0;
                for (const auto &name : fields)
                {
                    if (next == selected.size() || name != selected[next])
                        children.push_back(-1);
                    else
                    {
                        const auto slot = slots[next++];
                        children.push_back(
                            items[1].toBool() ? slot : visit(slot, p_read, p_full, false, p_depth + 1));
                    }
                }
                payload = {};
            }
            else if (tag == "dict" || tag == "list" || tag == "tuple")
            {
                for (const auto &child : node[2].toListRef())
                    children.push_back(visit(child.toInt(), p_read, p_full, false, p_depth + 1));
            }
            else if (tag == "Tensor")
            {
                auto tensor = payload.toTensor();
                if (p_read)
                {
                    if (tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kDouble)
                        tensor = tensor.to(c10::get_default_dtype_as_scalartype());
                }
                else
                {
                    tensor = tensor.detach().cpu();
                    if (p_full)
                        tensor = tensor.clone();
                    else if (tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kDouble)
                        tensor = tensor.to(at::kFloat, false, true);
                    else if (tensor.scalar_type() == at::kLong)
                        tensor = tensor.to(at::kInt);
                }
                payload = std::move(tensor);
            }
            else
                TORCH_CHECK_VALUE(tag == "ndarray" || tag == "NoneType" || tag == "int" || tag == "float" ||
                                      tag == "bool" || tag == "str",
                                  "Unknown model record type: ", tag);
            return host_callback(TORCHFEA_RECORD_BUILD,
                                 c10::ivalue::Tuple::create({p_slot, tag, fields, children, payload}))
                .toInt();
        }

        /// Encodes or restores a complete model value through the caller's object protocol.
        int64_t traverse_record(bool p_read, bool p_full, bool p_root)
        {
            return visit(0, p_read, p_full, p_root, 0);
        }

        using Json = nlohmann::json;

        /// Converts a host value into the portable NPZ descriptor without copying numerical buffers.
        Json encode_document_value(int64_t p_slot, size_t p_depth)
        {
            TORCH_CHECK_VALUE(p_depth < 512, "Archive nesting exceeds the supported depth");
            const auto description = host_callback(TORCHFEA_RECORD_SOURCE, p_slot).toTuple();
            const auto &node = description->elements();
            TORCH_CHECK_VALUE(node.size() == 2, "Expected an archive source kind and payload");
            const auto &kind = node[0].toStringRef();
            const auto &value = node[1];
            const auto encode = [&](int64_t slot) { return encode_document_value(slot, p_depth + 1); };
            if (kind == "json")
                return Json::parse(value.toStringRef());
            if (kind == "float")
                return Json{{"float", value.toStringRef()}};
            if (kind == "scalar")
                return Json{{"scalar", encode(value.toInt())}};
            if (kind == "external")
            {
                const auto &description = value.toTupleRef().elements();
                return Json{{"type", description.at(0).toStringRef()},
                            {"repr", description.at(1).toStringRef()}};
            }
            if (kind == "array")
            {
                const auto &array = value.toTupleRef().elements();
                return Json{{"array", Json::array({array.at(0).toInt(), array.at(1).toStringRef(),
                                                   host_list<int64_t>(array.at(2))})}};
            }
            if (kind == "objects" || kind == "object_items")
            {
                const auto &array = value.toTupleRef().elements();
                const auto shape = host_list<int64_t>(array.at(0));
                if (kind == "objects")
                    return Json{{"objects", encode(array.at(1).toInt())}, {"shape", shape}};
                Json items = Json::array();
                for (const auto &slot : array.at(1).toListRef())
                    items.push_back(encode(slot.toInt()));
                return Json{{"object_items", std::move(items)}, {"shape", shape}};
            }
            Json items = Json::array();
            if (kind == "map")
            {
                for (const auto &entry : value.toListRef())
                {
                    const auto &pair = entry.toTupleRef().elements();
                    auto key = encode(pair.at(0).toInt());
                    items.push_back(Json::array({std::move(key), encode(pair.at(1).toInt())}));
                }
                return Json{{"map", std::move(items)}};
            }
            TORCH_CHECK_VALUE(kind == "list" || kind == "tuple", "Unknown archive source type");
            for (const auto &slot : value.toListRef())
                items.push_back(encode(slot.toInt()));
            return kind == "list" ? Json{{"list", std::move(items)}} : items;
        }

        /// Checks exact integer bounds before an archive can reference a buffer or request an allocation.
        int64_t nonnegative(const Json &p_value)
        {
            TORCH_CHECK_VALUE(p_value.is_number_integer() && p_value >= 0 &&
                                  (!p_value.is_number_unsigned() || p_value.get<uint64_t>() <= INT64_MAX),
                              "Invalid archive dimension or buffer index");
            return p_value.get<int64_t>();
        }

        /// Validates the dimensions of a numerical or object array.
        Slots array_shape(const Json &p_value)
        {
            TORCH_CHECK_VALUE(p_value.is_array(), "Invalid archive array shape");
            Slots shape;
            for (const auto &size : p_value)
                shape.push_back(nonnegative(size));
            return shape;
        }

        /// Restores descriptor children before requesting the corresponding host collection or NumPy array.
        int64_t decode_document_value(const Json &p_value, size_t p_depth)
        {
            TORCH_CHECK_VALUE(p_depth < 512, "Archive nesting exceeds the supported depth");
            const auto build = [](std::string p_kind, Value p_value) {
                return host_callback(TORCHFEA_RECORD_VALUE,
                                     c10::ivalue::Tuple::create({std::move(p_kind), std::move(p_value)}))
                    .toInt();
            };
            const auto child = [&](const Json &item) { return decode_document_value(item, p_depth + 1); };
            const auto sequence = [&](const Json &entries) {
                TORCH_CHECK_VALUE(entries.is_array(), "Invalid archive sequence");
                Slots items;
                for (const auto &item : entries)
                    items.push_back(child(item));
                return items;
            };
            if (p_value.is_array())
                return build("tuple", sequence(p_value));
            if (!p_value.is_object())
                return build("json", p_value.dump());
            if (p_value.contains("map"))
            {
                Slots entries;
                for (const auto &pair : p_value.at("map"))
                {
                    TORCH_CHECK_VALUE(pair.is_array() && pair.size() == 2, "Invalid archive mapping");
                    entries.push_back(child(pair[0]));
                    entries.push_back(child(pair[1]));
                }
                return build("map", std::move(entries));
            }
            if (p_value.contains("list"))
                return build("list", sequence(p_value.at("list")));
            if (p_value.contains("float"))
                return build("float", p_value.at("float").get<std::string>());
            if (p_value.contains("scalar"))
                return build("scalar", child(p_value.at("scalar")));
            if (p_value.contains("object_items"))
                return build("object_items",
                             c10::ivalue::Tuple::create(
                                 {array_shape(p_value.at("shape")), sequence(p_value.at("object_items"))}));
            TORCH_CHECK_VALUE(p_value.contains("array"), "Unknown archive descriptor");
            const auto &array = p_value.at("array");
            TORCH_CHECK_VALUE(array.is_array() && array.size() == 3 && array[1].is_string(),
                              "Invalid archive array");
            return build("array",
                         c10::ivalue::Tuple::create(
                             {nonnegative(array[0]), array[1].get<std::string>(), array_shape(array[2])}));
        }

        /// Writes the native descriptor for the caller's root value.
        std::string encode_document()
        {
            return encode_document_value(0, 0).dump();
        }

        /// Reads an NPZ descriptor and returns the host slot that owns the restored value.
        int64_t decode_document(const std::string &p_document)
        {
            try
            {
                return decode_document_value(Json::parse(p_document), 0);
            }
            catch (const Json::exception &error)
            {
                throw std::invalid_argument(error.what());
            }
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("archive_encode_document", &encode_document);
            m.def("archive_decode_document", &decode_document);
            m.def("archive_native_members", &native_archive_members);
            m.def("archive_fields", &describe_fields);
            m.def("archive_traverse", &traverse_record);
        }
    }

    DefinitionSchema definition_schema(const std::string &p_tag, const Names &p_selected,
                                       const Names &p_excluded)
    {
        DefinitionSchema result;
        std::istringstream lineage(p_tag);
        for (std::string name; std::getline(lineage, name, '.');)
        {
            result.m_native.clear();
            const auto entry = model_classes.find(name);
            if (entry == model_classes.end())
                continue;
            const auto &schema = entry->second;
            result.m_native = schema.m_native;
            if (!schema.m_selected.empty())
                result.m_selected = schema.m_selected;
            for (const auto &field : schema.m_excluded)
                append(result.m_excluded, field);
            result.m_exact_fields |= name == "Assembly" || name == "FEAController";
            result.m_base_object |= name == "BaseObj";
            result.m_load |= name == "BaseLoad";
        }
        if (!p_selected.empty())
            result.m_selected = p_selected;
        for (const auto &field : p_excluded)
            append(result.m_excluded, field);
        return result;
    }
}
