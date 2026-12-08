#include "interfaces.h"
#include <type_traits>

namespace torchfea
{
    c10::IValue Serializable::_serialize_obj(const Fields &p_fields)
    {
        c10::impl::GenericDict result(c10::StringType::get(), c10::AnyType::get());
        for (const auto &[name, value] : p_fields)
            result.insert(name, std::visit([](const auto &p_value) -> c10::IValue {
                using Value = std::decay_t<decltype(p_value)>;
                if constexpr (std::is_same_v<Value, std::monostate>)
                    return {};
                else if constexpr (std::is_same_v<Value, Flags> || std::is_same_v<Value, NamedTensors>)
                {
                    c10::impl::GenericDict fields(c10::StringType::get(), c10::AnyType::get());
                    for (const auto &[name, value] : p_value)
                        fields.insert(name, value);
                    return fields;
                }
                else
                    return c10::IValue(p_value);
            }, value));
        return result;
    }
} // namespace torchfea
