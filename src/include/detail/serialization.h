#pragma once

#include "interfaces.h"

#include <charconv>
#include <stdexcept>

namespace torchfea::detail
{
    /// LibTorch dictionary keys cannot be tuples. This prefix is outside valid Python UTF-8 strings.
    inline constexpr std::string_view tuple_key_prefix = "\xfftuple:";
    /// Encodes integer tuple keys used by the edge-to-midpoint map in a LibTorch dictionary.
    ///
    /// @param[in] p_key Python dictionary key.
    /// @return Hashable key for native storage.
    inline c10::IValue dictionary_key(const c10::IValue &p_key)
    {
        if (!p_key.isTuple())
        {
            return p_key;
        }
        std::string key(tuple_key_prefix);
        for (const auto &index : p_key.toTupleRef().elements())
        {
            key += std::to_string(index.toInt()) + ",";
        }
        return key;
    }
    /// Restores the Python key for archive writing and checksum calculation.
    ///
    /// @param[in] p_key Key from the native attribute dictionary.
    /// @return Original Python key, including the ordered integer tuple for a mesh edge.
    inline c10::IValue python_key(const c10::IValue &p_key)
    {
        if (!p_key.isString() || !p_key.toStringRef().starts_with(tuple_key_prefix))
        {
            return p_key;
        }
        std::string_view text(p_key.toStringRef());
        text.remove_prefix(tuple_key_prefix.size());
        std::vector<c10::IValue> values;
        while (!text.empty())
        {
            int64_t index;
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), index);
            if (parsed.ec != std::errc{} || parsed.ptr == text.data() + text.size() || *parsed.ptr != ',')
            {
                throw std::invalid_argument("Invalid serialized tuple key.");
            }
            values.emplace_back(index);
            text.remove_prefix(parsed.ptr - text.data() + 1);
        }
        return c10::ivalue::Tuple::create(std::move(values));
    }
    /// Creates a dictionary with dynamically typed keys and values.
    ///
    /// @return Empty attribute dictionary.
    inline c10::impl::GenericDict dictionary()
    {
        return c10::impl::GenericDict(c10::AnyType::get(), c10::AnyType::get());
    }
    /// Creates a list of heterogeneous serialized values.
    ///
    /// @return Empty attribute list.
    inline c10::impl::GenericList list()
    {
        return c10::impl::GenericList(c10::AnyType::get());
    }
    /// Pairs an attribute payload with its Python type.
    ///
    /// @param[in] p_value Attribute data.
    /// @param[in] p_tag Serialized type name.
    /// @return Pair used in a NumPy object array.
    inline c10::IValue tagged(c10::IValue p_value, const std::string &p_tag)
    {
        return c10::ivalue::Tuple::create({std::move(p_value), p_tag});
    }
    /// Reads the payload of a serialized attribute.
    ///
    /// @param[in] p_value Tagged pair.
    /// @return Reference to its first element.
    inline const c10::IValue &payload(const c10::IValue &p_value)
    {
        return p_value.toTupleRef().elements().at(0);
    }
    /// Reads the Python type name of a serialized attribute.
    ///
    /// @param[in] p_value Tagged pair.
    /// @return Reference to its type name.
    inline const std::string &tag(const c10::IValue &p_value)
    {
        return p_value.toTupleRef().elements().at(1).toStringRef();
    }
} // namespace torchfea::detail
