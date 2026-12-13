#pragma once

#include <filesystem>
#include <optional>
#include <string_view>

namespace torchfea
{
    /// Minimum severity accepted by a TorchFEA log destination.
    enum class LogLevel
    {
        debug,    ///< Detailed solver diagnostics.
        info,     ///< Progress and results.
        warning,  ///< Recoverable problems.
        error     ///< Failed operations.
    };

    /// Configures console output and an optional append-only log file.
    ///
    /// @param[in] p_level Minimum severity written to the console.
    /// @param[in] p_log_file File to append to, or no value for console output only.
    /// @param[in] p_file_log_level Minimum severity written to the file.
    /// @throws std::runtime_error If the requested file cannot be opened.
    void enable_logging(LogLevel p_level = LogLevel::info,
                        const std::optional<std::filesystem::path> &p_log_file = {},
                        LogLevel p_file_log_level = LogLevel::info);

    /// Writes one line and flushes each destination that accepts its severity.
    ///
    /// @param[in] p_level Severity of the message.
    /// @param[in] p_message Message text without a trailing newline.
    void log_message(LogLevel p_level, std::string_view p_message);

    /// @return Whether to show the interactive Newton table on the console.
    bool show_iteration_progress();
}  // namespace torchfea
