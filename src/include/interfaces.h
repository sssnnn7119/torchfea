#pragma once
#include <ATen/core/ivalue.h>
#include <map>
#include <string>

namespace torchfea
{
    /// Supplies the persistent attributes of a model object for archive traversal.
    class Serializable
    {
      public:
        /// Collects the object's persistent field values.
        /// @return Fields keyed by their declared names.
        virtual std::map<std::string, c10::IValue> _serialize() const = 0;
        /// Releases the serializable object.
        virtual ~Serializable() = default;
    };
} // namespace torchfea
