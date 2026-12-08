#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/core/ivalue.h>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace torchfea
{
    /// Supplies the persistent attributes of a model object for archive traversal.
    class Serializable
    {
      public:
        using Flags = std::map<std::string, bool>;
        using NamedTensors = std::vector<std::pair<std::string, at::Tensor>>;
        using Field = std::variant<std::monostate, bool, int64_t, double, std::string, std::vector<int64_t>,
                                   at::Tensor, Flags, NamedTensors, c10::IValue>;
        using Fields = std::map<std::string, Field>;

        /// Collects the object's persistent field values.
        /// @return Fields keyed by their declared names.
        virtual Fields _serialize() const = 0;
        /// Converts a field map to native dictionaries, retaining tensor values and nested objects.
        /// @param[in] p_fields Persistent attributes of a native model object.
        /// @return Dictionary containing the object's field values.
        static c10::IValue _serialize_obj(const Fields &p_fields);
        /// Releases the serializable object.
        virtual ~Serializable() = default;
    };
} // namespace torchfea
