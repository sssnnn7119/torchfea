#include "model_hash.h"

#include "detail/serialization.h"

#include <torch/types.h>
#include <zlib.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace torchfea
{
    namespace
    {
        bool tagged(const c10::IValue &p_value)
        {
            return p_value.isTuple() && p_value.toTupleRef().elements().size() == 2 &&
                   p_value.toTupleRef().elements()[1].isString();
        }
        c10::IValue _tagged_payload(const c10::IValue &p_value, const std::string &p_tag)
        {
            return tagged(p_value) && detail::tag(p_value) == p_tag ? detail::payload(p_value)
                                                                    : c10::IValue{};
        }
        bool _is_generated_node_set(const std::string &p_name)
        {
            return p_name == "all" || p_name == "surface_all" || p_name.starts_with("gmsh_nodes_") ||
                   (p_name.starts_with("surface_") && p_name.ends_with("_nodes"));
        }
        bool unordered_key(const std::string &p_key)
        {
            return p_key == "set_nodes" || p_key == "set_elements" || p_key == "material_element_indices" ||
                   p_key == "_gmsh_vertex_nodes" || p_key == "_gmsh_surface_nodes" ||
                   p_key == "_gmsh_volume_elements";
        }
        std::string numpy_dtype(const at::ScalarType p_type)
        {
            switch (p_type)
            {
            case at::kBool:
                return "bool";
            case at::kByte:
                return "uint8";
            case at::kChar:
                return "int8";
            case at::kShort:
                return "int16";
            case at::kInt:
                return "int32";
            case at::kLong:
                return "int64";
            case at::kUInt16:
                return "uint16";
            case at::kUInt32:
                return "uint32";
            case at::kUInt64:
                return "uint64";
            case at::kHalf:
                return "float16";
            case at::kFloat:
                return "float32";
            case at::kDouble:
                return "float64";
            case at::kComplexFloat:
                return "complex64";
            case at::kComplexDouble:
                return "complex128";
            default:
                throw std::invalid_argument("Unsupported NumPy dtype for identity hashing.");
            }
        }
        std::string float_text(const double p_value)
        {
            if (std::isnan(p_value))
            {
                return "NaN";
            }
            if (std::isinf(p_value))
            {
                return p_value < 0 ? "-Infinity" : "Infinity";
            }
            char buffer[64];
            auto end =
                std::to_chars(buffer, buffer + sizeof(buffer), p_value, std::chars_format::scientific).ptr;
            const std::string scientific(buffer, end);
            const int exp = std::stoi(scientific.substr(scientific.find('e') + 1));
            if (exp < -4 || exp >= 16)
            {
                return scientific;
            }
            end = std::to_chars(buffer, buffer + sizeof(buffer), p_value, std::chars_format::fixed).ptr;
            std::string fixed(buffer, end);
            return fixed.find('.') == fixed.npos ? fixed + ".0" : fixed;
        }
        std::string quote(const std::string &p_text, const bool p_json)
        {
            const char mark =
                p_json || (p_text.find('\'') != p_text.npos && p_text.find('"') == p_text.npos) ? '"' : '\'';
            constexpr char hex[] = "0123456789abcdef";
            std::string result(1, mark);
            for (const unsigned char ch : p_text)
            {
                if (ch == mark || ch == '\\')
                {
                    result += '\\';
                    result += static_cast<char>(ch);
                }
                else if (ch == '\n')
                {
                    result += "\\n";
                }
                else if (ch == '\r')
                {
                    result += "\\r";
                }
                else if (ch == '\t')
                {
                    result += "\\t";
                }
                else if (ch == '\b' && p_json)
                {
                    result += "\\b";
                }
                else if (ch == '\f' && p_json)
                {
                    result += "\\f";
                }
                else if (ch < 32 || (!p_json && ch == 127))
                {
                    result += p_json ? "\\u00" : "\\x";
                    result += hex[ch >> 4];
                    result += hex[ch & 15];
                }
                else
                {
                    result += static_cast<char>(ch);
                }
            }
            return result + mark;
        }
        std::vector<c10::IValue> items(const c10::IValue &p_value)
        {
            return p_value.isTuple() ? p_value.toTupleRef().elements().vec() : p_value.toList().vec();
        }
        c10::IValue tuple(std::vector<c10::IValue> p_values)
        {
            return c10::ivalue::Tuple::create(std::move(p_values));
        }
        std::string repr(const c10::IValue &p_value)
        {
            if (p_value.isString())
            {
                return quote(p_value.toStringRef(), false);
            }
            if (p_value.isInt())
            {
                return std::to_string(p_value.toInt());
            }
            if (p_value.isDouble())
            {
                return float_text(p_value.toDouble());
            }
            if (p_value.isBool())
            {
                return p_value.toBool() ? "True" : "False";
            }
            if (p_value.isNone())
            {
                return "None";
            }
            if (const auto a = _tagged_payload(p_value, "__ndarray__"); a.isTensor())
            {
                const auto flat = a.toTensor().to(torch::kLong).reshape({-1});
                std::vector<std::string> labels;
                size_t width = 1;
                for (int64_t i = 0; i < flat.numel(); ++i)
                {
                    if (flat.numel() > 1000 && i >= 3 && i < flat.numel() - 3)
                    {
                        if (i == 3)
                        {
                            labels.emplace_back("...");
                        }
                        continue;
                    }
                    labels.push_back(std::to_string(flat[i].item<int64_t>()));
                    width = std::max(width, labels.back().size());
                }
                if (labels.empty())
                {
                    return "array([], dtype=int64)";
                }
                // NumPy's default array repr uses 75 columns, including the closing brackets.
                constexpr size_t last_value_column = 73;
                std::string text = "array([";
                size_t column = text.size();
                for (size_t i = 0; i < labels.size(); ++i)
                {
                    const auto length = labels[i] == "..." ? labels[i].size() : width;
                    if (i)
                    {
                        if (column + 2 + length > last_value_column)
                        {
                            text += ",\n       ";
                            column = 7;
                        }
                        else
                        {
                            text += ", ";
                            column += 2;
                        }
                    }
                    text.append(length - labels[i].size(), ' ');
                    text += labels[i];
                    column += length;
                }
                text += ']';
                if (flat.numel() > 1000)
                {
                    const auto shape = "shape=(" + std::to_string(flat.numel()) + ",)";
                    text += column + 4 + shape.size() > 75 ? ",\n      " : ", ";
                    text += shape;
                }
                return text + ')';
            }
            if (p_value.isTuple() || p_value.isList())
            {
                std::string text = p_value.isTuple() ? "(" : "[";
                const auto values = items(p_value);
                for (size_t i = 0; i < values.size(); ++i)
                {
                    if (i)
                    {
                        text += ", ";
                    }
                    text += repr(values[i]);
                }
                if (p_value.isTuple() && values.size() == 1)
                {
                    text += ',';
                }
                return text + (p_value.isTuple() ? ")" : "]");
            }
            throw std::invalid_argument("Unsupported identity key.");
        }
        c10::IValue _canonical_array(torch::Tensor p_value, const bool p_unordered = false,
                                     const bool p_numeric_coordinates = false)
        {
            if (p_value.numel() == 1)
            {
                return c10::IValue(p_value.reshape({-1})[0].item());
            }
            if (p_numeric_coordinates)
            {
                p_value = p_value.to(torch::kDouble);
            }
            if (p_unordered && p_value.dim() == 1)
            {
                if (c10::isIntegralType(p_value.scalar_type(), false))
                {
                    p_value = p_value.to(torch::kLong);
                }
                p_value = std::get<0>(p_value.reshape({-1}).sort());
            }
            return detail::tagged(p_value.contiguous(), "__ndarray__");
        }
        c10::IValue _canonical_serialized(const c10::IValue &p_value, const std::string &p_key = {},
                                          bool p_unordered = false, bool p_ignore_load_parameters = false);
        c10::IValue _surface_collection(const c10::IValue &p_value)
        {
            auto raw = _tagged_payload(p_value, "list");
            if (raw.isNone())
            {
                raw = _tagged_payload(p_value, "tuple");
            }
            if (raw.isNone())
            {
                return _canonical_serialized(p_value);
            }
            std::vector<c10::IValue> faces;
            for (const auto &face : items(raw))
            {
                auto pair = _tagged_payload(face, "list");
                if (pair.isNone())
                {
                    pair = _tagged_payload(face, "tuple");
                }
                if (pair.isNone() || items(pair).size() != 2)
                {
                    faces.push_back(_canonical_serialized(face));
                    continue;
                }
                const auto values = items(pair);
                auto element_ids = _tagged_payload(values[0], "ndarray");
                element_ids = element_ids.isTensor() ? _canonical_array(element_ids.toTensor(), true)
                                                     : _canonical_serialized(values[0], {}, true);
                const auto side = _canonical_serialized(values[1]);
                faces.push_back(tuple({element_ids, side}));
            }
            const auto sort_key = [](const c10::IValue &p_face) {
                if (p_face.isTuple() && p_face.toTupleRef().elements().size() == 2)
                {
                    const auto &pair = p_face.toTupleRef().elements();
                    return std::pair{repr(pair[1]), repr(pair[0])};
                }
                return std::pair{repr(p_face), std::string{}};
            };
            std::stable_sort(faces.begin(), faces.end(),
                             [&](const auto &a, const auto &b) { return sort_key(a) < sort_key(b); });
            return tuple(std::move(faces));
        }
        c10::IValue _canonical_mapping(const c10::impl::GenericDict &p_value, const std::string &p_key,
                                       const bool p_ignore_load_parameters)
        {
            auto result = detail::dictionary();
            for (const auto &item : p_value)
            {
                const auto item_key = item.key().isString() ? item.key().toStringRef() : repr(item.key());
                if (p_key == "set_nodes" && _is_generated_node_set(item_key))
                {
                    continue;
                }
                if (p_key == "set_elements" && item_key == "all")
                {
                    continue;
                }
                const bool surface = p_key == "_surface_dict" || p_key == "_gmsh_surface_sets";
                if (surface && item_key == "extern")
                {
                    continue;
                }
                result.insert(item.key(), surface
                                              ? _surface_collection(item.value())
                                              : _canonical_serialized(item.value(), {}, unordered_key(p_key),
                                                                      p_ignore_load_parameters));
            }
            return result;
        }
        bool has_class(const std::string &p_chain, const std::string_view p_name)
        {
            for (auto pos = p_chain.find(p_name); pos != p_chain.npos; pos = p_chain.find(p_name, pos + 1))
            {
                const auto end = pos + p_name.size();
                if (end == p_chain.size() || p_chain[end] == '.')
                {
                    return true;
                }
            }
            return false;
        }
        bool skips_enabled(const std::string &p_class)
        {
            return has_class(p_class, ".Couple") || has_class(p_class, ".Pressure") ||
                   has_class(p_class, ".Penalty_DoF") || p_class.find("._PenaltyJoint.") != p_class.npos ||
                   p_class.find(".ContactBase.") != p_class.npos;
        }
        c10::IValue _canonical_serialized(const c10::IValue &p_value, const std::string &p_key,
                                          const bool p_unordered, const bool p_ignore_load_parameters)
        {
            if (tagged(p_value))
            {
                const auto &tag = detail::tag(p_value);
                const auto &v = detail::payload(p_value);
                if (tag == "bool" || tag == "int" || tag == "float" || tag == "str" || tag == "NoneType")
                {
                    return v;
                }
                if ((tag == "ndarray" || tag == "Tensor") && v.isTensor())
                {
                    return _canonical_array(v.toTensor(), p_unordered,
                                            p_key == "node" || p_key == "point" || p_key == "_translation" ||
                                                p_key == "_rotation" || p_key == "_ref_location");
                }
                if (tag == "dict")
                {
                    return _canonical_mapping(v.toGenericDict(), p_key, p_ignore_load_parameters);
                }
                if (tag == "list" || tag == "tuple")
                {
                    std::vector<c10::IValue> values;
                    for (const auto &item : items(v))
                    {
                        values.push_back(
                            _canonical_serialized(item, p_key, p_unordered, p_ignore_load_parameters));
                    }
                    return tuple(std::move(values));
                }
                if (tag.starts_with("Serializable") && v.isGenericDict())
                {
                    const auto fields = v.toGenericDict();
                    auto payload = detail::dictionary();
                    for (const auto &field : fields)
                    {
                        const auto &item_key = field.key().toStringRef();
                        const auto item = field.value();
                        if (item_key == "_RGC_requirements" ||
                            (item_key == "enabled" && detail::tag(item) == "NoneType" && skips_enabled(tag)))
                        {
                            continue;
                        }
                        if (detail::tag(item) == "NoneType")
                        {
                            if (item_key == "enabled")
                            {
                                payload.insert(item_key, true);
                            }
                            continue;
                        }
                        if (has_class(tag, ".LinearElastic") && (item_key == "lambda_" || item_key == "mu"))
                        {
                            continue;
                        }
                        if (p_ignore_load_parameters && tag.find(".BaseLoad.") != tag.npos &&
                            item_key == "_parameters")
                        {
                            continue;
                        }
                        if (has_class(tag, ".FEAController") && item_key == "cad")
                        {
                            auto cad_parts = _tagged_payload(item, "dict");
                            if (cad_parts.isNone() && detail::payload(item).isGenericDict())
                            {
                                const auto cad = detail::payload(item).toGenericDict();
                                if (cad.contains("parts"))
                                {
                                    cad_parts = _tagged_payload(cad.at("parts"), "dict");
                                }
                            }
                            if (cad_parts.isNone() || cad_parts.toGenericDict().empty())
                            {
                                continue;
                            }
                        }
                        if (item_key == "material_element_indices")
                        {
                            const auto assignments = _tagged_payload(item, "dict");
                            if (assignments.isGenericDict())
                            {
                                const auto regions = assignments.toGenericDict();
                                if (regions.empty())
                                {
                                    continue;
                                }
                                if (regions.size() == 1 && fields.contains("_elems"))
                                {
                                    const auto &element_data =
                                        detail::payload(fields.at("_elems")).toTensor();
                                    const auto indices = detail::payload(regions.begin()->value()).toTensor();
                                    const auto expected =
                                        torch::arange(element_data.size(0), indices.options());
                                    if (std::get<0>(indices.reshape({-1}).sort()).equal(expected))
                                    {
                                        continue;
                                    }
                                }
                            }
                        }
                        payload.insert(item_key,
                                       _canonical_serialized(item, item_key, unordered_key(item_key),
                                                             p_ignore_load_parameters));
                    }
                    return tuple({payload, tag});
                }
            }
            if (p_value.isGenericDict())
            {
                return _canonical_mapping(p_value.toGenericDict(), p_key, p_ignore_load_parameters);
            }
            if (p_value.isList() || p_value.isTuple())
            {
                std::vector<c10::IValue> values;
                for (const auto &item : items(p_value))
                {
                    values.push_back(
                        _canonical_serialized(item, p_key, p_unordered, p_ignore_load_parameters));
                }
                return tuple(std::move(values));
            }
            if (p_value.isTensor())
            {
                return _canonical_array(p_value.toTensor(), p_unordered);
            }
            return p_value;
        }

        unsigned long crc(const unsigned long p_checksum, const std::string_view p_bytes)
        {
            return crc32_z(p_checksum, reinterpret_cast<const Bytef *>(p_bytes.data()), p_bytes.size());
        }
        unsigned long _update_checksum(unsigned long p_checksum, const c10::IValue &p_value)
        {
            if (p_value.isTensor())
            {
                return _update_checksum(
                    crc(p_checksum, "tensor:"),
                    detail::tagged(p_value.toTensor().detach().cpu().contiguous(), "__ndarray__"));
            }
            if (const auto array = _tagged_payload(p_value, "__ndarray__"); array.isTensor())
            {
                const auto value = array.toTensor().contiguous();
                p_checksum = crc(p_checksum, "ndarray:");
                p_checksum = crc(p_checksum, numpy_dtype(value.scalar_type()));
                std::string shape = "[";
                for (int64_t i = 0; i < value.dim(); ++i)
                {
                    if (i)
                    {
                        shape += ", ";
                    }
                    shape += std::to_string(value.size(i));
                }
                p_checksum = crc(p_checksum, shape + "]");
                return value.nbytes() ? crc(p_checksum, {static_cast<const char *>(value.const_data_ptr()),
                                                         value.nbytes()})
                                      : p_checksum;
            }
            if (p_value.isGenericDict())
            {
                p_checksum = crc(p_checksum, "dict{");
                const auto value = p_value.toGenericDict();
                std::vector<std::pair<std::string, c10::IValue>> keys;
                keys.reserve(value.size());
                for (const auto &item : value)
                {
                    keys.emplace_back(repr(detail::python_key(item.key())), item.key());
                }
                std::stable_sort(keys.begin(), keys.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
                for (const auto &[text, item_key] : keys)
                {
                    p_checksum = _update_checksum(p_checksum, detail::python_key(item_key));
                    p_checksum = _update_checksum(p_checksum, value.at(item_key));
                }
                return crc(p_checksum, "}");
            }
            if (p_value.isTuple() || p_value.isList())
            {
                const auto values = items(p_value);
                if (values.size() == 2 && values[1].isString() &&
                    (values[1].toStringRef() == "list" || values[1].toStringRef() == "tuple"))
                {
                    p_checksum = crc(p_checksum, "sequence-tagged[");
                    p_checksum = _update_checksum(p_checksum, values[0]);
                }
                else
                {
                    p_checksum = crc(p_checksum, "sequence[");
                    for (const auto &item : values)
                    {
                        p_checksum = _update_checksum(p_checksum, item);
                    }
                }
                return crc(p_checksum, "]");
            }
            const auto data = p_value.isString() ? quote(p_value.toStringRef(), true)
                              : p_value.isNone() ? "null"
                              : p_value.isBool() ? (p_value.toBool() ? "true" : "false")
                                                 : repr(p_value);
            return crc(p_checksum, data + ";");
        }
    } // namespace
    std::string stable_hash(const c10::IValue &p_value)
    {
        std::ostringstream out;
        out << std::hex << std::setw(8) << std::setfill('0') << _update_checksum(0, p_value);
        return out.str();
    }
    std::string controller_model_hash(const Serializable &p_controller)
    {
        const auto serialized_model = _canonical_serialized(p_controller._serialize());
        return stable_hash(serialized_model);
    }
    std::string controller_result_compatibility_hash(const Serializable &p_controller)
    {
        const auto serialized_model = _canonical_serialized(p_controller._serialize(), {}, false, true);
        return stable_hash(serialized_model);
    }
} // namespace torchfea
