#include "cad/gmsh.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace torchfea::cad
{
    namespace
    {
        std::mutex session_mutex;
        std::filesystem::path library_hint;
#ifdef _WIN32
        constexpr auto filename = "gmsh-4.15.dll";
#elif defined(__APPLE__)
        constexpr auto filename = "libgmsh.4.15.dylib";
#else
        constexpr auto filename = "libgmsh.so.4.15";
#endif
        auto open_library()
        {
            std::vector<std::filesystem::path> paths;
            if (const auto *file = std::getenv("TORCHFEA_GMSH_LIBRARY"); file && *file)
            {
                paths.emplace_back(file);
            }
            else
            {
                if (!library_hint.empty())
                    paths.push_back(library_hint);
                for (const auto *key : {"GMSH_ROOT", "CONDA_PREFIX"})
                {
                    if (const auto *prefix = std::getenv(key); prefix && *prefix)
                    {
                        for (const auto *dir : {"lib", "bin", "Library/bin", ""})
                            paths.push_back(std::filesystem::path(prefix) / dir / filename);
                    }
                }
                paths.emplace_back(filename);
            }
            std::string reason;
            for (const auto &path : paths)
            {
#ifdef _WIN32
                const auto handle = LoadLibraryExW(path.c_str(), nullptr,
                                                   LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                                       (path.is_absolute() ? LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR : 0));
                if (handle)
                    return handle;
                if (reason.empty() || std::filesystem::is_regular_file(path))
                    reason = path.string() + " (Windows error " + std::to_string(GetLastError()) + ")";
#else
                const auto handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (handle)
                    return handle;
                const auto *error = dlerror();
                if (paths.size() == 1 || !path.has_parent_path() || std::filesystem::is_regular_file(path))
                {
                    if (!reason.empty())
                        reason += " / ";
                    reason += error ? error : path.string();
                }
#endif
            }
            throw std::runtime_error(
                "Cannot load Gmsh 4.15. Check the Gmsh installation or set TORCHFEA_GMSH_LIBRARY. " + reason);
        }
    }

    void GmshSession::set_library(const std::filesystem::path &p_path)
    {
        const std::lock_guard lock(session_mutex);
        library_hint = p_path;
    }

    void *GmshSession::symbol(const char *p_name)
    {
        // Keep the SDK loaded. Unloading it can invalidate OCC and OpenMP globals.
        static const auto library = open_library();
#ifdef _WIN32
        auto *address = reinterpret_cast<void *>(GetProcAddress(library, p_name));
#else
        auto *address = dlsym(library, p_name);
#endif
        if (!address)
            throw std::runtime_error(std::string("Missing Gmsh 4.15 symbol: ") + p_name);
        return address;
    }

    void GmshSession::_fail(const char *p_name)
    {
        GmshArray<char> message;
        int error = 0;
        TORCHFEA_GMSH_SYMBOL(LoggerGetLastError)(&message.m_data, &error);
        throw std::runtime_error(std::string(p_name) + ": " + (message.m_data ? message.m_data : "Gmsh failed"));
    }

    GmshSession::GmshSession() : m_lock(session_mutex)
    {
        if (TORCHFEA_GMSH(IsInitialized))
            throw std::runtime_error(
                "Gmsh is already initialized. Finalize the external session before using TorchFEA CAD.");
        symbol("gmshFinalize");
        symbol("gmshFree");
        TORCHFEA_GMSH(Initialize, 0, nullptr, 0, 0);
        try
        {
            TORCHFEA_GMSH(OptionSetNumber, "General.Terminal", 0.);
            GmshArray<char> version;
            TORCHFEA_GMSH(OptionGetString, "General.Version", &version.m_data);
            if (!version.m_data || !std::string_view(version.m_data).starts_with("4.15."))
                throw std::runtime_error("TorchFEA CAD requires Gmsh 4.15.x.");
            TORCHFEA_GMSH(ModelAdd, "TorchFEA");
        }
        catch (...)
        {
            int error = 0;
            TORCHFEA_GMSH_SYMBOL(Finalize)(&error);
            throw;
        }
    }

    GmshSession::~GmshSession()
    {
        int error = 0;
        TORCHFEA_GMSH_SYMBOL(Finalize)(&error);
    }
}
