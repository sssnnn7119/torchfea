#include "model_hash.h"
#include "io/definition_record.h"
#include <nlohmann/json.hpp>
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace torchfea
{
    namespace
    {
        using Json = nlohmann::json;

        /// Computes CRC32 for an arbitrarily sized byte span, including empty arrays.
        uint32_t checksum(std::span<const uint8_t> p_data)
        {
            uLong crc = 0;
            while (!p_data.empty())
            {
                const auto count =
                    static_cast<uInt>(std::min<size_t>(p_data.size(), std::numeric_limits<uInt>::max()));
                crc = crc32(crc, p_data.data(), count);
                p_data = p_data.subspan(count);
            }
            return static_cast<uint32_t>(crc);
        }

        /// Reads a potentially unaligned little-endian scalar from a numerical array.
        template <typename T> T read_scalar(const uint8_t *p_bytes)
        {
            std::array<uint8_t, sizeof(T)> data;
            std::memcpy(data.data(), p_bytes, sizeof(T));
            if constexpr (std::endian::native == std::endian::big)
                std::reverse(data.begin(), data.end());
            return std::bit_cast<T>(data);
        }

        /// Decodes a numerical array used for coordinates, indices or a single scalar.
        Json numbers(std::span<const uint8_t> p_data, const std::string &p_dtype)
        {
            Json result = Json::array();
            auto unpack = [&]<typename T>() {
                if (p_data.size() % sizeof(T))
                    throw std::invalid_argument("Invalid numerical array byte length");
                for (size_t i = 0; i < p_data.size(); i += sizeof(T))
                    result.push_back(read_scalar<T>(p_data.data() + i));
            };
            if (p_dtype == "|b1")
            {
                for (const auto byte : p_data)
                    result.push_back(byte != 0);
            }
            else if (p_dtype == "|u1")
                unpack.operator()<uint8_t>();
            else if (p_dtype == "|i1")
                unpack.operator()<int8_t>();
            else if (p_dtype == "<i2")
                unpack.operator()<int16_t>();
            else if (p_dtype == "<u2")
                unpack.operator()<uint16_t>();
            else if (p_dtype == "<i4")
                unpack.operator()<int32_t>();
            else if (p_dtype == "<u4")
                unpack.operator()<uint32_t>();
            else if (p_dtype == "<i8")
                unpack.operator()<int64_t>();
            else if (p_dtype == "<u8")
                unpack.operator()<uint64_t>();
            else if (p_dtype == "<f4")
                unpack.operator()<float>();
            else if (p_dtype == "<f8")
                unpack.operator()<double>();
            else
                return nullptr;
            return result;
        }

        /// Tests whether a serialized value has the named two-field type tag.
        bool tagged(const Json &p_value, std::string_view p_tag)
        {
            return p_value.is_array() && p_value.size() == 2 && p_value[1] == p_tag;
        }

        /// Recognizes generated mesh sets and exterior faces omitted from model identity.
        bool generated(std::string_view p_field, const std::string &p_key)
        {
            if (p_field == "set_nodes")
                return p_key == "all" || p_key == "surface_all" || p_key.starts_with("gmsh_nodes_") ||
                       (p_key.starts_with("surface_") && p_key.ends_with("_nodes"));
            return (p_field == "set_elements" && p_key == "all") ||
                   ((p_field == "_surface_dict" || p_field == "_gmsh_surface_sets") && p_key == "extern");
        }

        const std::set<std::string> unordered_fields{
            "set_nodes",          "set_elements",        "material_element_indices",
            "_gmsh_vertex_nodes", "_gmsh_surface_nodes", "_gmsh_volume_elements"};
        const std::set<std::string> coordinate_fields{"node", "point", "_translation", "_rotation",
                                                      "_ref_location"};

        /// Applies model field selection and canonicalizes borrowed arrays before hashing.
        struct Definition
        {
            const Json &m_classes;
            std::span<const torchfea_bytes> m_arrays;
            bool m_model;
            bool m_compatibility;

            /// Returns a canonical numerical scalar, set, coordinate array or typed byte fingerprint.
            Json array(const Json &p_value, const std::string &p_field, bool p_unordered) const
            {
                const auto id = p_value.at(0).get<size_t>();
                if (id >= m_arrays.size())
                    throw std::out_of_range("Invalid model hash array index");
                const auto &buffer = m_arrays[id];
                if (!buffer.data && buffer.count)
                    throw std::invalid_argument("Null model hash array");
                const std::span data(static_cast<const uint8_t *>(buffer.data), buffer.count);
                const auto &dtype = p_value.at(1).get_ref<const std::string &>();
                const auto &shape = p_value.at(2);
                const bool scalar =
                    std::all_of(shape.begin(), shape.end(), [](const Json &n) { return n == 1; });
                if (m_model &&
                    (scalar || (p_unordered && shape.size() == 1) || coordinate_fields.contains(p_field)))
                {
                    auto values = numbers(data, dtype);
                    if (values.is_array())
                    {
                        if (scalar)
                            return values.at(0);
                        if (p_unordered && shape.size() == 1)
                            std::sort(values.begin(), values.end());
                        if (coordinate_fields.contains(p_field))
                            for (auto &value : values)
                                value = value.get<double>();
                        return Json{{"values", std::move(values)}, {"shape", shape}};
                    }
                }
                return Json{{"dtype", dtype}, {"shape", shape}, {"crc32", checksum(data)}};
            }

            /// Canonicalizes the binding's scalar, array, sequence, mapping and model object representations.
            Json canonical(const Json &v, const std::string &field = {}, bool unordered = false) const
            {
                if (v.is_object() && v.contains("array"))
                    return array(v.at("array"), field, unordered);
                if (v.is_object() && v.contains("objects"))
                    return Json{{"objects", canonical(v.at("objects"), field, unordered)},
                                {"shape", v.at("shape")}};
                if (v.is_object() && v.contains("list"))
                    return sequence(v.at("list"), field, unordered);
                if (v.is_object() && v.contains("map"))
                    return mapping(v.at("map"), field, nullptr, {});
                if (!v.is_array())
                    return v;
                if (m_model && v.size() == 2 && v[1].is_string())
                {
                    const auto &tag = v[1].get_ref<const std::string &>();
                    if (v[0].contains("map") && (m_classes.contains(tag) || tag.starts_with("Serializable.")))
                    {
                        const auto declared = m_classes.value(tag, Json::array());
                        // Native callers can still supply a complete three-field class description.
                        if (declared.size() == 3)
                            return Json::array({mapping(v[0].at("map"), {}, &declared, tag), tag});
                        using Names = std::vector<std::string>;
                        const auto schema = declared.empty() ? definition_schema(tag) :
                            definition_schema(tag, declared.at(0).get<Names>(), declared.at(1).get<Names>());
                        const Json meta = Json::array({schema.m_selected, schema.m_excluded, schema.m_load});
                        return Json::array({mapping(v[0].at("map"), {}, &meta, tag), tag});
                    }
                    if (tag == "list" || tag == "tuple")
                        return canonical(v[0], field, unordered);
                    if (tag == "dict" || tag == "Tensor" || tag == "ndarray" || tag == "int" ||
                        tag == "bool" || tag == "float" || tag == "str" || tag == "NoneType")
                        return canonical(v[0], field, unordered);
                }
                return sequence(v, field, unordered);
            }

            /// Preserves ordinary sequence order while sorting unordered surface face definitions.
            Json sequence(const Json &v, const std::string &field, bool unordered) const
            {
                Json output = Json::array();
                for (const auto &item : v)
                    output.push_back(canonical(item, field, unordered));
                return output;
            }

            /// Identifies a derived assignment covering every element exactly once.
            bool full_assignment(const Json &entries, const Json &value) const
            {
                if (!tagged(value, "dict"))
                    return false;
                const auto &assignments = value[0].at("map");
                if (assignments.empty())
                    return true;
                if (assignments.size() != 1)
                    return false;
                for (const auto &entry : entries)
                {
                    if (entry.at(0) != "_elems")
                        continue;
                    const auto &elements = entry.at(1);
                    const auto &indices = assignments.at(0).at(1);
                    if (!(tagged(elements, "ndarray") || tagged(elements, "Tensor")) ||
                        !(tagged(indices, "ndarray") || tagged(indices, "Tensor")))
                        return false;
                    const auto &shape = elements[0].at("array").at(2);
                    if (shape.empty())
                        return false;
                    const auto &descriptor = indices[0].at("array");
                    const auto id = descriptor.at(0).get<size_t>();
                    if (id >= m_arrays.size())
                        throw std::out_of_range("Invalid material assignment buffer");
                    const auto &buffer = m_arrays[id];
                    if (!buffer.data && buffer.count)
                        throw std::invalid_argument("Null material assignment buffer");
                    auto ids = numbers({buffer.data, buffer.count}, descriptor.at(1).get<std::string>());
                    if (!ids.is_array() || ids.size() != shape.at(0).get<size_t>())
                        return false;
                    std::sort(ids.begin(), ids.end());
                    for (size_t i = 0; i < ids.size(); ++i)
                        if (ids[i] != i)
                            return false;
                    return true;
                }
                return false;
            }

            /// Recognizes an empty CAD definition stored as a mapping or a model object.
            bool empty_cad(const Json &v) const
            {
                if (tagged(v, "dict"))
                    return v[0].at("map").empty();
                if (v.is_array() && !v.empty() && v[0].contains("map"))
                    for (const auto &item : v[0].at("map"))
                        if (item.at(0) == "parts" && tagged(item.at(1), "dict"))
                            return item[1][0].at("map").empty();
                return true;
            }

            /// Applies class metadata and omits derived, generated and load-only fields as appropriate.
            Json mapping(const Json &entries, const std::string &field, const Json *meta,
                         const std::string &class_name) const
            {
                Json result = Json::array();
                for (const auto &entry : entries)
                {
                    const auto &key = entry.at(0), &value = entry.at(1);
                    const auto name = key.is_string() ? key.get<std::string>() : std::string{};
                    if (m_model && generated(field, name))
                        continue;
                    if (meta)
                    {
                        const auto &selected = meta->at(0), &excluded = meta->at(1);
                        if (std::find(excluded.begin(), excluded.end(), name) != excluded.end() ||
                            (!selected.empty() &&
                             std::find(selected.begin(), selected.end(), name) == selected.end()) ||
                            name == "_RGC_requirements" ||
                            (m_compatibility && meta->at(2) == true && name == "_parameters") ||
                            (class_name.find("LinearElastic") != std::string::npos &&
                             (name == "lambda_" || name == "mu")))
                            continue;
                        if ((name == "cad" && class_name.find("FEAController") != std::string::npos &&
                             empty_cad(value)) ||
                            (name == "material_element_indices" && full_assignment(entries, value)))
                            continue;
                        if (tagged(value, "NoneType"))
                        {
                            if (name == "enabled")
                                result.push_back(Json::array({key, true}));
                            continue;
                        }
                    }
                    const auto child_field = meta ? name : field;
                    const bool surface =
                        child_field == "_surface_dict" || child_field == "_gmsh_surface_sets";
                    auto child =
                        canonical(value, child_field, unordered_fields.contains(child_field) || surface);
                    if (m_model && surface && child.is_array())
                        std::sort(child.begin(), child.end());
                    result.push_back(Json::array({canonical(key), std::move(child)}));
                }
                std::sort(result.begin(), result.end());
                return Json{{"map", std::move(result)}};
            }
        };
    } // namespace

    std::array<uint32_t, 2> definition_hash(std::string_view p_document,
                                            std::span<const torchfea_bytes> p_arrays, bool p_model)
    {
        const auto doc = Json::parse(p_document);
        Definition definition{doc.at("classes"), p_arrays, p_model, false};
        auto hash = [&] {
            const auto bytes = Json::to_cbor(definition.canonical(doc.at("root")));
            return checksum(bytes);
        };
        const auto strict = hash();
        definition.m_compatibility = true;
        return {strict, p_model ? hash() : strict};
    }
} // namespace torchfea
