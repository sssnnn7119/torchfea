#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace torchfea::cli
{
    /// One invocation of the standalone solver.
    struct Arguments
    {
        std::filesystem::path m_input;      ///< Input model archive.
        std::filesystem::path m_output;     ///< Results directory or destination model for conversion.
        std::filesystem::path m_log;        ///< Append-only log file.
        std::vector<std::string> m_devices; ///< Optional worker list in scheduling order.
        bool m_convert = false;             ///< Convert a legacy model without running a solve.
        bool m_info = false;                ///< Print model metadata without initializing devices.
        bool m_check = false;               ///< Build runtimes and validate the load tree.
        bool m_vtu = false;                 ///< Export accepted states for ParaView.
        bool m_verbose = false;             ///< Include debug messages on the console.
        bool m_quiet = false;               ///< Suppress progress on the console.
        bool m_help = false;                ///< Display usage.
        bool m_version = false;             ///< Display the release version.
    };

    /// Parses native arguments, excluding the executable name.
    ///
    /// @param[in] p_args Command-line tokens in their native filesystem encoding.
    /// @return Validated options with default paths resolved relative to the model.
    Arguments parse_arguments(const std::vector<std::filesystem::path> &p_args);
} // namespace torchfea::cli
