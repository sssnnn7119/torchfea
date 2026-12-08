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
#include <charconv>
#include <numeric>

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
                if (id >= this->m_arrays.size())
                    throw std::out_of_range("Invalid model hash array index");
                const auto &buffer = this->m_arrays[id];
                if (!buffer.m_data && buffer.m_count)
                    throw std::invalid_argument("Null model hash array");
                const std::span data(static_cast<const uint8_t *>(buffer.m_data), buffer.m_count);
                const auto &dtype = p_value.at(1).get_ref<const std::string &>();
                const auto &shape = p_value.at(2);
                const bool scalar = std::accumulate(shape.begin(), shape.end(), int64_t{1},
                    [](int64_t p_n, const Json &p_dimension) { return p_n * p_dimension.get<int64_t>(); }) == 1;
                std::vector<uint8_t> storage(data.begin(), data.end());
                std::string canonical_dtype = dtype;
                if (this->m_model && (scalar || (p_unordered && shape.size() == 1) || coordinate_fields.contains(p_field)))
                {
                    auto values = numbers(data, dtype);
                    if (values.is_array())
                    {
                        if (scalar)
                            return values.at(0);
                        if (p_unordered && shape.size() == 1)
                            std::sort(values.begin(), values.end());
                        if (coordinate_fields.contains(p_field) ||
                            (p_unordered && shape.size() == 1 && (dtype.find('i') != std::string::npos || dtype.find('u') != std::string::npos)))
                        {
                            storage.clear();
                            const bool floating = coordinate_fields.contains(p_field);
                            canonical_dtype = floating ? "<f8" : "<i8";
                            for (const auto &value : values)
                            {
                                auto bytes = floating ? std::bit_cast<std::array<uint8_t, 8>>(value.get<double>())
                                                      : std::bit_cast<std::array<uint8_t, 8>>(value.get<int64_t>());
                                if constexpr (std::endian::native == std::endian::big)
                                    std::reverse(bytes.begin(), bytes.end());
                                storage.insert(storage.end(), bytes.begin(), bytes.end());
                            }
                        }
                        else if (p_unordered && shape.size() == 1)
                        {
                            const auto width = shape.at(0).get<size_t>() ? data.size() / shape.at(0).get<size_t>() : 0;
                            std::vector<size_t> order(values.size());
                            std::iota(order.begin(), order.end(), 0);
                            const auto original = numbers(data, dtype);
                            std::stable_sort(order.begin(), order.end(), [&](size_t p_a, size_t p_b) { return original[p_a] < original[p_b]; });
                            storage.clear();
                            for (const auto index : order)
                                storage.insert(storage.end(), data.begin() + index * width, data.begin() + (index + 1) * width);
                        }
                    }
                }
                return Json{{"ndarray", Json{{"dtype", canonical_dtype}, {"shape", shape}, {"data", Json::binary(storage)}}}};
            }

            /// Canonicalizes the binding's scalar, array, sequence, mapping and model object representations.
            Json canonical(const Json &p_v, const std::string &p_field = {}, bool p_unordered = false) const
            {
                if (p_v.is_object() && p_v.contains("tensor"))
                    return Json{{"tensor", this->array(p_v.at("tensor"), p_field, p_unordered)}};
                if (p_v.is_object() && p_v.contains("array"))
                    return this->array(p_v.at("array"), p_field, p_unordered);
                if (p_v.is_object() && p_v.contains("objects"))
                    return this->m_model ? this->canonical(p_v.at("objects")) :
                        Json{{"objects", this->canonical(p_v.at("objects"))}, {"shape", p_v.at("shape")}};
                if (p_v.is_object() && p_v.contains("list"))
                    return this->sequence(p_v.at("list"), p_field, p_unordered);
                if (p_v.is_object() && p_v.contains("map"))
                    return this->mapping(p_v.at("map"), p_field, nullptr, {});
                if (!p_v.is_array())
                    return p_v;
                if (this->m_model && p_v.size() == 2 && p_v[1].is_string())
                {
                    const auto &tag = p_v[1].get_ref<const std::string &>();
                    if (p_v[0].contains("map") && (this->m_classes.contains(tag) || tag.starts_with("Serializable.")))
                    {
                        const auto declared = this->m_classes.value(tag, Json::array());
                        // Native callers can still supply a complete three-field class description.
                        if (declared.size() == 3)
                            return Json::array({this->mapping(p_v[0].at("map"), {}, &declared, tag), tag});
                        using Names = std::vector<std::string>;
                        const auto schema = declared.empty() ? definition_schema(tag) :
                            definition_schema(tag, declared.at(0).get<Names>(), declared.at(1).get<Names>());
                        const Json meta = Json::array({schema.m_selected, schema.m_excluded, schema.m_load});
                        return Json::array({this->mapping(p_v[0].at("map"), {}, &meta, tag), tag});
                    }
                    if (tag == "list" || tag == "tuple")
                        return this->canonical(p_v[0], p_field, p_unordered);
                    if (tag == "dict" || tag == "Tensor" || tag == "ndarray" || tag == "int" ||
                        tag == "bool" || tag == "float" || tag == "str" || tag == "NoneType")
                        return this->canonical(p_v[0], p_field, p_unordered);
                }
                return this->sequence(p_v, p_field, p_unordered);
            }

            /// Preserves ordinary sequence order while sorting unordered surface face definitions.
            Json sequence(const Json &p_v, const std::string &p_field, bool p_unordered) const
            {
                Json output = Json::array();
                for (const auto &item : p_v)
                    output.push_back(this->canonical(item, p_field, p_unordered));
                return output;
            }

            /// Identifies a derived assignment covering every element exactly once.
            bool full_assignment(const Json &p_entries, const Json &p_value) const
            {
                if (!tagged(p_value, "dict"))
                    return false;
                const auto &assignments = p_value[0].at("map");
                if (assignments.empty())
                    return true;
                if (assignments.size() != 1)
                    return false;
                for (const auto &entry : p_entries)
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
                    if (id >= this->m_arrays.size())
                        throw std::out_of_range("Invalid material assignment buffer");
                    const auto &buffer = this->m_arrays[id];
                    if (!buffer.m_data && buffer.m_count)
                        throw std::invalid_argument("Null material assignment buffer");
                    auto ids = numbers({buffer.m_data, buffer.m_count}, descriptor.at(1).get<std::string>());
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
            bool empty_cad(const Json &p_v) const
            {
                if (tagged(p_v, "dict"))
                    return p_v[0].at("map").empty();
                if (p_v.is_array() && !p_v.empty() && p_v[0].contains("map"))
                    for (const auto &item : p_v[0].at("map"))
                        if (item.at(0) == "parts" && tagged(item.at(1), "dict"))
                            return item[1][0].at("map").empty();
                return true;
            }

            /// Applies class metadata and omits derived, generated and load-only fields as appropriate.
            Json mapping(const Json &p_entries, const std::string &p_field, const Json *p_meta,
                         const std::string &p_class_name) const
            {
                Json result = Json::array();
                for (const auto &entry : p_entries)
                {
                    const auto &key = entry.at(0), &value = entry.at(1);
                    const auto name = key.is_string() ? key.get<std::string>() : std::string{};
                    if (this->m_model && generated(p_field, name))
                        continue;
                    if (p_meta)
                    {
                        const auto &selected = p_meta->at(0), &excluded = p_meta->at(1);
                        if (std::find(excluded.begin(), excluded.end(), name) != excluded.end() ||
                            (!selected.empty() &&
                             std::find(selected.begin(), selected.end(), name) == selected.end()) ||
                            name == "_RGC_requirements" ||
                            (this->m_compatibility && p_meta->at(2) == true && name == "_parameters") ||
                            (p_class_name.find("LinearElastic") != std::string::npos &&
                             (name == "lambda_" || name == "mu")))
                            continue;
                        if ((name == "cad" && p_class_name.find("FEAController") != std::string::npos &&
                             this->empty_cad(value)) ||
                            (name == "material_element_indices" && this->full_assignment(p_entries, value)))
                            continue;
                        if (tagged(value, "NoneType"))
                        {
                            if (name == "enabled")
                                result.push_back(Json::array({key, true}));
                            continue;
                        }
                    }
                    const auto child_field = p_meta ? name : p_field;
                    const bool surface =
                        child_field == "_surface_dict" || child_field == "_gmsh_surface_sets";
                    auto child =
                        this->canonical(value, child_field, unordered_fields.contains(child_field) || surface);
                    if (this->m_model && surface && child.is_array())
                        std::sort(child.begin(), child.end());
                    result.push_back(Json::array({this->canonical(key), std::move(child)}));
                }
                std::sort(result.begin(), result.end());
                return Json{{"map", std::move(result)}};
            }
        };
        /// Appends a byte sequence to a running CRC32 checksum.
        uint32_t append_checksum(uint32_t p_checksum, std::span<const uint8_t> p_data)
        {
            auto crc = static_cast<uLong>(p_checksum);
            while (!p_data.empty())
            {
                const auto count = static_cast<uInt>(std::min<size_t>(p_data.size(), std::numeric_limits<uInt>::max()));
                crc = crc32(crc, p_data.data(), count);
                p_data = p_data.subspan(count);
            }
            return static_cast<uint32_t>(crc);
        }

        /// Appends a UTF-8 type tag or JSON scalar to a running CRC32 checksum.
        uint32_t append_checksum(uint32_t p_checksum, std::string_view p_text)
        {
            return append_checksum(p_checksum, {reinterpret_cast<const uint8_t *>(p_text.data()), p_text.size()});
        }

        /// Formats a scalar float with Python's shortest JSON representation.
        std::string float_json(double p_value)
        {
            std::array<char, 64> buffer;
            const auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), p_value).ptr;
            std::string value(buffer.data(), end);
            const auto exp_pos = value.find('e');
            if (exp_pos != std::string::npos)
            {
                const auto exponent = std::stoi(value.substr(exp_pos + 1));
                auto digits = value.substr(0, exp_pos);
                const bool negative = digits.starts_with('-');
                if (negative)
                    digits.erase(0, 1);
                auto point = digits.find('.');
                if (point == std::string::npos)
                    point = digits.size();
                else
                    digits.erase(point, 1);
                if (exponent >= -4 && exponent < 16)
                {
                    const auto decimal = static_cast<int>(point) + exponent;
                    if (decimal <= 0)
                        value = "0." + std::string(-decimal, '0') + digits;
                    else if (decimal >= static_cast<int>(digits.size()))
                        value = digits + std::string(decimal - digits.size(), '0') + ".0";
                    else
                        value = digits.substr(0, decimal) + "." + digits.substr(decimal);
                    return negative ? "-" + value : value;
                }
                auto magnitude = std::to_string(std::abs(exponent));
                if (magnitude.size() < 2)
                    magnitude.insert(0, "0");
                return value.substr(0, exp_pos) + "e" + (exponent < 0 ? "-" : "+") + magnitude;
            }
            if (value.find('.') == std::string::npos)
                value += ".0";
            return value;
        }

        /// Returns the NumPy spelling of a portable numerical dtype.
        std::string numpy_dtype(const std::string &p_dtype)
        {
            const std::map<std::string, std::string> names{
                {"|b1", "bool"}, {"|u1", "uint8"}, {"|i1", "int8"},
                {"<i2", "int16"}, {"<u2", "uint16"}, {"<i4", "int32"}, {"<u4", "uint32"},
                {"<i8", "int64"}, {"<u8", "uint64"}, {"<f4", "float32"}, {"<f8", "float64"},
                {"<f2", "float16"}, {"<c8", "complex64"}, {"<c16", "complex128"}};
            const auto name = names.find(p_dtype);
            return name == names.end() ? p_dtype : name->second;
        }

        /// Formats ordinary mapping keys in Python repr order.
        std::string repr_key(const Json &p_key)
        {
            if (!p_key.is_string())
                return p_key.is_number_float() ? float_json(p_key.get<double>()) : p_key.dump();
            auto value = p_key.get<std::string>();
            const char quote = value.find('\'') != std::string::npos && value.find('"') == std::string::npos ? '"' : '\'';
            std::string output(1, quote);
            for (const auto character : value)
            {
                if (character == quote || character == '\\')
                    output += '\\';
                output += character;
            }
            return output + quote;
        }

        /// Updates CRC32 using the reference's array, dictionary, sequence and scalar type tags.
        uint32_t _update_checksum(uint32_t p_checksum, const Json &p_value)
        {
            if (p_value.is_object() && p_value.contains("tensor"))
                return _update_checksum(append_checksum(p_checksum, "tensor:"), p_value.at("tensor"));
            if (p_value.is_object() && p_value.contains("ndarray"))
            {
                const auto &array = p_value.at("ndarray");
                auto crc = append_checksum(p_checksum, "ndarray:");
                crc = append_checksum(crc, numpy_dtype(array.at("dtype").get<std::string>()));
                std::string shape = "[";
                for (size_t i = 0; i < array.at("shape").size(); ++i)
                    shape += (i ? ", " : "") + array.at("shape")[i].dump();
                crc = append_checksum(crc, shape + "]");
                return append_checksum(crc, std::span<const uint8_t>(array.at("data").get_binary()));
            }
            if (p_value.is_object() && p_value.contains("map"))
            {
                auto crc = append_checksum(p_checksum, "dict{");
                auto entries = p_value.at("map");
                std::stable_sort(entries.begin(), entries.end(), [](const Json &p_a, const Json &p_b) {
                    return repr_key(p_a[0]) < repr_key(p_b[0]);
                });
                for (const auto &entry : entries)
                {
                    crc = _update_checksum(crc, entry[0]);
                    crc = _update_checksum(crc, entry[1]);
                }
                return append_checksum(crc, "}");
            }
            if (p_value.is_array())
            {
                if (p_value.size() == 2 && (p_value[1] == "list" || p_value[1] == "tuple"))
                    return append_checksum(_update_checksum(append_checksum(p_checksum, "sequence-tagged["), p_value[0]), "]");
                auto crc = append_checksum(p_checksum, "sequence[");
                for (const auto &item : p_value)
                    crc = _update_checksum(crc, item);
                return append_checksum(crc, "]");
            }
            if (p_value.is_object() && p_value.contains("objects"))
            {
                auto crc = append_checksum(p_checksum, "ndarray:object");
                auto shape = p_value.at("shape").dump();
                for (size_t i = 0; (i = shape.find(',', i)) != std::string::npos; i += 2)
                    shape.insert(i + 1, " ");
                crc = append_checksum(crc, shape);
                return _update_checksum(crc, p_value.at("objects"));
            }
            if (p_value.is_object() && p_value.contains("float"))
            {
                const auto value = p_value.at("float").get<std::string>();
                return append_checksum(p_checksum, (value == "nan" ? "NaN" : value == "inf" ? "Infinity" : "-Infinity") + std::string(";"));
            }
            if (p_value.is_object() && p_value.contains("type") && p_value.contains("repr"))
                return append_checksum(append_checksum(p_checksum, p_value.at("type").get<std::string>() + ":"), p_value.at("repr").get<std::string>());
            const auto value = p_value.is_number_float() ? float_json(p_value.get<double>()) : p_value.dump(-1, ' ', false);
            return append_checksum(p_checksum, value + ";");
        }
    } // namespace

    std::array<uint32_t, 2> definition_hash(std::string_view p_document,
                                            std::span<const torchfea_bytes> p_arrays, bool p_model)
    {
        const auto doc = Json::parse(p_document);
        Definition definition{doc.at("classes"), p_arrays, p_model, false};
        auto hash = [&] {
            return _update_checksum(0, definition.canonical(doc.at("root")));
        };
        const auto strict = hash();
        definition.m_compatibility = true;
        return {strict, p_model ? hash() : strict};
    }
} // namespace torchfea
