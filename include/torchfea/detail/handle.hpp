#pragma once

#include <torchfea.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <span>
#include <cstdint>

namespace torchfea::api
{
    /// Failure reported by the C API on the calling thread.
    class Error final : public std::runtime_error
    {
    public:
        /// Copy the diagnostic before any subsequent call can replace it.
        /// @param[in] p_status Failed C API status.
        explicit Error(torchfea_status p_status)
            : std::runtime_error(torchfea_function_Error_get_last_error()), m_status(p_status)
        {
        }

        /// Read the status that produced this exception.
        /// @return Original C API status.
        [[nodiscard]] torchfea_status status() const noexcept { return this->m_status; }

    private:
        torchfea_status m_status;
    };

    namespace detail
    {

        /// Translate an unsuccessful C call into an exception.
        /// @param[in] p_status Return value of the C function.
        inline void check(torchfea_status p_status)
        {
            if (p_status != TORCHFEA_OK)
            {
                throw Error(p_status);
            }
        }

        /// Collect the trailing result of a status-returning C call.
        /// @param[in] p_call Entry point from the public header.
        /// @param[in] p_args Input arguments in ABI order.
        /// @return Value written on success.
        template <class Result, class Function, class... Args>
        [[nodiscard]] inline Result output(Function p_call, Args... p_args)
        {
            Result result{};
            check(p_call(p_args..., &result));
            return result;
        }

        /// Borrow UTF-8 names for the duration of a C call.
        /// @param[in] p_names Strings owned by the caller.
        /// @return Pointers into the supplied strings.
        [[nodiscard]] inline std::vector<const char *> names(const std::vector<std::string> &p_names)
        {
            std::vector<const char *> result;
            result.reserve(p_names.size());
            for (const auto &name : p_names)
            {
                result.push_back(name.c_str());
            }
            return result;
        }

        /// Copy a borrowed string before its owner changes.
        /// @param[in] p_value Borrowed UTF-8 text or null for absent metadata.
        /// @return An independent string, empty for null.
        [[nodiscard]] inline std::string text(const char *p_value)
        {
            return p_value ? p_value : "";
        }

        /// Own one opaque object. Only its originating library may free it.
        template <class T, auto Destroy> class Handle
        {
            struct Deleter
            {
                void operator()(T *p_handle) const noexcept { Destroy(p_handle); }
            };

        public:
            /// Take ownership of a C API result.
            /// @param[in] p_owned Owned handle, never a borrowed component.
            explicit Handle(T *p_owned) noexcept : m_handle(p_owned) {}

            /// Borrow the handle without transferring ownership.
            /// @return Pointer valid until the owner is moved or destroyed.
            [[nodiscard]] T *get() const noexcept { return this->m_handle.get(); }

        protected:
            Handle() = default;
            std::unique_ptr<T, Deleter> m_handle;
        };

        /// A component is valid only while its parent remains alive and unchanged.
        template <class T> class View
        {
        public:
            /// Reference a component of a live parent.
            /// @param[in] p_view Borrowed handle, never destroyed by the view.
            explicit View(T *p_view) noexcept : m_view(p_view) {}

            View(const View &) noexcept = default;
            View &operator=(const View &) noexcept = default;

            /// Transfer a view together with any owner in a derived object.
            /// @param[in] p_other Source view, cleared on transfer.
            View(View &&p_other) noexcept : m_view(std::exchange(p_other.m_view, nullptr)) {}

            /// Replace the borrowed pointer and clear the source.
            /// @param[in] p_other View to transfer.
            /// @return Updated view.
            View &operator=(View &&p_other) noexcept
            {
                this->m_view = std::exchange(p_other.m_view, nullptr);
                return *this;
            }

            /// Access the underlying component.
            /// @return Borrowed C handle.
            [[nodiscard]] T *get() const noexcept { return this->m_view; }

        private:
            T *m_view;
        };
    }
}
