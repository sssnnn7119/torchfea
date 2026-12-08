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
        /// A material and its local element rows. An undefined index tensor selects the whole block.
        using Value = std::pair<std::shared_ptr<Materials_Base>, torch::Tensor>;
        struct promise_type;
        /// Coroutine frame producing successive material assignments.
        using Handle = std::coroutine_handle<promise_type>;

        // The C++ coroutine protocol prescribes these method and type names.
        /// Retains the currently yielded assignment and propagates coroutine failures.
        struct promise_type
        {
            /// Borrowed assignment valid until iteration resumes.
            const Value *m_value = nullptr;
            /// Exception caught while producing the next assignment.
            std::exception_ptr m_error;

            /// Creates the range that owns this coroutine frame.
            ///
            /// @return Range starting before the first assignment.
            MaterialContributions get_return_object() noexcept
            {
                return MaterialContributions(Handle::from_promise(*this));
            }
            /// Defers iteration until the first advance.
            ///
            /// @return Initial suspension point.
            std::suspend_always initial_suspend() const noexcept
            {
                return {};
            }
            /// Keeps the completed coroutine frame alive for the range.
            ///
            /// @return Final suspension point.
            std::suspend_always final_suspend() const noexcept
            {
                return {};
            }
            /// Publishes an assignment until iteration resumes.
            ///
            /// @param[in] p_value Material and optional local element indices.
            /// @return Suspension point at the current assignment.
            std::suspend_always yield_value(const Value &p_value) noexcept
            {
                this->m_value = &p_value;
                return {};
            }
            /// Completes iteration after the final assignment.
            void return_void() const noexcept
            {
            }
            /// Records the current exception for the iterator to rethrow.
            void unhandled_exception() noexcept
            {
                this->m_error = std::current_exception();
            }
        };

        /// Single-pass iterator over assignments produced by the owning range.
        class Iterator
        {
          public:
            /// Creates an iterator borrowing an existing coroutine frame.
            ///
            /// @param[in] p_handle Frame owned by the material contribution range.
            explicit Iterator(Handle p_handle) : m_handle(p_handle)
            {
            }
            /// Reads the current material assignment.
            ///
            /// @return Borrowed pair valid until the next advance.
            const Value &operator*() const
            {
                return *this->m_handle.promise().m_value;
            }
            /// Tests whether iteration has completed.
            ///
            /// @return True after the final assignment.
            bool operator==(std::default_sentinel_t) const
            {
                return this->m_handle.done();
            }
            /// Advances the coroutine and propagates a failure from the producer.
            ///
            /// @return This iterator at the next assignment or end.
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
            /// Handle to the coroutine frame used for iteration.
            Handle m_handle;
        };

        MaterialContributions(const MaterialContributions &) = delete;
        MaterialContributions &operator=(const MaterialContributions &) = delete;
        /// Destroys the owned coroutine frame.
        ~MaterialContributions()
        {
            this->m_handle.destroy();
        }

        /// Advances to the first material assignment.
        ///
        /// @return Iterator borrowing this range.
        Iterator begin() const
        {
            Iterator iterator(this->m_handle);
            ++iterator;
            return iterator;
        }
        /// Supplies the sentinel used to test for exhaustion.
        ///
        /// @return End-of-range sentinel.
        std::default_sentinel_t end() const
        {
            return {};
        }

      private:
        /// Handle to the coroutine frame used for iteration.
        Handle m_handle;

        /// Takes ownership of a suspended coroutine.
        ///
        /// @param[in] p_handle Coroutine frame destroyed with this range.
        explicit MaterialContributions(Handle p_handle) : m_handle(p_handle)
        {
        }
    };
} // namespace torchfea
