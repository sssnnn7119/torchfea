#pragma once
#include <ATen/core/ivalue.h>
#include <optional>
#include <type_traits>
#include <utility>

namespace torchfea
{
    /// An editable value distinguishes a missing attribute from an explicitly cleared one.
    template <class T> struct DefinitionMember
    {
        std::optional<T> m_value;
        bool m_initialized = false;

        /// Returns the current value, including None for a cleared attribute.
        c10::IValue get() const
        {
            TORCH_CHECK_INDEX(this->m_initialized, "Uninitialized definition attribute");
            return this->m_value ? c10::IValue(*this->m_value) : c10::IValue{};
        }

        /// Validates the replacement before publishing it. Tensor transfers retain autograd history.
        void set(c10::IValue p_value)
        {
            if (p_value.isTensor() && !p_value.toTensor().is_cpu())
                p_value = p_value.toTensor().cpu();
            if (p_value.isNone())
                this->m_value.reset();
            else if constexpr (std::is_same_v<T, c10::IValue>)
                this->m_value = std::move(p_value);
            else if constexpr (std::is_same_v<T, double>)
                this->m_value = p_value.toScalar().toDouble();
            else
                this->m_value = p_value.to<T>();
            this->m_initialized = true;
        }
    };

} // namespace torchfea
