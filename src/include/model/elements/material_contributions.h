#pragma once

#include "model/elements/materials/base.h"

#include <coroutine>
#include <exception>
#include <iterator>
#include <memory>
#include <utility>

namespace torchfea
{
    /// Single-pass range for the material and optional local indices yielded by BaseElement.
    class MaterialContributions
    {
      public:
        using Value = std::pair<std::shared_ptr<Materials_Base>, torch::Tensor>;
        struct promise_type;
        using Handle = std::coroutine_handle<promise_type>;

        // The C++ coroutine protocol prescribes these method and type names.
        struct promise_type
        {
            const Value *m_value = nullptr;
            std::exception_ptr m_error;

            MaterialContributions get_return_object() noexcept
            {
                return MaterialContributions(Handle::from_promise(*this));
            }
            std::suspend_always initial_suspend() const noexcept
            {
                return {};
            }
            std::suspend_always final_suspend() const noexcept
            {
                return {};
            }
            std::suspend_always yield_value(const Value &p_value) noexcept
            {
                this->m_value = &p_value;
                return {};
            }
            void return_void() const noexcept
            {
            }
            void unhandled_exception() noexcept
            {
                this->m_error = std::current_exception();
            }
        };

        class Iterator
        {
          public:
            explicit Iterator(Handle p_handle) : m_handle(p_handle)
            {
            }
            const Value &operator*() const
            {
                return *this->m_handle.promise().m_value;
            }
            bool operator==(std::default_sentinel_t) const
            {
                return this->m_handle.done();
            }
            Iterator &operator++()
            {
                this->m_handle.resume();
                if (this->m_handle.promise().m_error)
                {
                    std::rethrow_exception(this->m_handle.promise().m_error);
                }
                return *this;
            }

          private:
            Handle m_handle;
        };

        MaterialContributions(const MaterialContributions &) = delete;
        MaterialContributions &operator=(const MaterialContributions &) = delete;
        ~MaterialContributions()
        {
            this->m_handle.destroy();
        }

        Iterator begin() const
        {
            Iterator iterator(this->m_handle);
            ++iterator;
            return iterator;
        }
        std::default_sentinel_t end() const
        {
            return {};
        }

      private:
        Handle m_handle;

        explicit MaterialContributions(Handle p_handle) : m_handle(p_handle)
        {
        }
    };
} // namespace torchfea
