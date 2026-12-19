#pragma once

#include "cad/mesh.h"
#include <gmsh/gmshc.h>
#include <filesystem>
#include <mutex>
#include <span>
#include <type_traits>

namespace torchfea::cad
{
    /// Serializes access to the process-wide Gmsh API and owns one temporary model.
    class GmshSession final
    {
    public:
        /// Initializes a private session. A caller-owned Gmsh session cannot be borrowed.
        GmshSession();
        ~GmshSession();
        GmshSession(const GmshSession &) = delete;
        GmshSession &operator=(const GmshSession &) = delete;

        /// @param[in] p_path Optional SDK path discovered by the language binding.
        static void set_library(const std::filesystem::path &p_path);

        /// @param[in] p_name Exported C function.
        /// @return Address in the lazily loaded Gmsh library.
        static void *symbol(const char *p_name);

        /// Calls a Gmsh C function with its trailing error slot.
        /// @param[in] p_name Function name used in diagnostics.
        /// @param[in] p_function Function resolved against the SDK header.
        /// @param[in] p_args Arguments preceding the error slot.
        /// @return Value returned by Gmsh on success.
        template <class F, class... Args> static auto call(const char *p_name, F p_function, Args... p_args)
        {
            int error = 0;
            if constexpr (std::is_void_v<std::invoke_result_t<F, Args..., int *>>)
            {
                p_function(p_args..., &error);
                if (error)
                    _fail(p_name);
            }
            else
            {
                const auto result = p_function(p_args..., &error);
                if (error)
                    _fail(p_name);
                return result;
            }
        }

    private:
        std::unique_lock<std::mutex> m_lock; ///< Held through finalization.
        [[noreturn]] static void _fail(const char *p_name);
    };

    // Resolve against the SDK declarations without creating a link-time dependency.
#define TORCHFEA_GMSH_SYMBOL(name) reinterpret_cast<decltype(&gmsh##name)>(GmshSession::symbol("gmsh" #name))
#define TORCHFEA_GMSH(name, ...) GmshSession::call("gmsh" #name, TORCHFEA_GMSH_SYMBOL(name) __VA_OPT__(, ) __VA_ARGS__)

    /// Owns a Gmsh-allocated output array until its contents have been copied.
    template <class T> struct GmshArray
    {
        T *m_data = nullptr; ///< SDK buffer, freed with its own allocator.
        size_t m_size = 0;   ///< Number of entries.
        GmshArray() = default;
        GmshArray(const GmshArray &) = delete;
        GmshArray &operator=(const GmshArray &) = delete;
        ~GmshArray()
        {
            if (this->m_data)
            {
                if constexpr (std::is_pointer_v<T>)
                {
                    for (auto *entry : this->values())
                        TORCHFEA_GMSH_SYMBOL(Free)(entry);
                }
                TORCHFEA_GMSH_SYMBOL(Free)(this->m_data);
            }
        }
        /// @return Borrowed view of the entries.
        std::span<const T> values() const { return {this->m_data, this->m_size}; }
    };

    /// @param[in] p_size Target mesh size.
    /// @return Triangulated model surfaces.
    TriangleMesh generate_preview(double p_size);

    /// @param[in] p_size Target mesh size.
    /// @param[in] p_exterior Name for the full exterior.
    /// @return Mesh copied from the active model.
    MeshData generate_volume(double p_size, const std::string &p_exterior);
}
