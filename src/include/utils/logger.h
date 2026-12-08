#pragma once
#include "torchfea.h"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string_view>

namespace torchfea
{
    class Logger
    {
      public:
        /// Returns the logger shared by the native library and its language bindings.
        ///
        /// @return Logger shared by the native library and its language bindings.
        static Logger &instance();

        /// Replaces both output destinations after successfully opening the requested file.
        /// @param[in] p_level Minimum severity written to stderr.
        /// @param[in] p_path Optional UTF-8 log destination (empty for console only).
        /// @param[in] p_file_level Minimum severity appended to the file.
        void configure(int p_level, const std::filesystem::path &p_path, int p_file_level);

        /// Closes the file and silences both destinations.
        void disable();

        /// Opens the legacy per-solve trace without truncating an active shared log.
        /// @param[in] p_path Requested iteration trace path.
        /// @return Output stream owned by the current solve.
        std::ofstream open_iteration_trace(const std::filesystem::path &p_path);

        /// Writes one record, formatting its fields only when a destination accepts its severity.
        /// @param[in] p_level Numeric severity, using the Python logging scale.
        /// @param[in] p_name Module producing the record.
        /// @param[in] p_fields Message fragments in display order.
        template <typename... Fields>
        void write(int p_level, std::string_view p_name, const Fields &...p_fields)
        {
            if (p_level < this->m_minimum.load(std::memory_order_relaxed))
                return;
            std::ostringstream message;
            (message << ... << p_fields);
            this->emit(p_level, p_name, message.str());
        }

      private:
        std::mutex m_mutex;
        std::atomic<int> m_minimum{INT32_MAX};
        bool m_enabled = false;
        int m_console_level = TORCHFEA_LOG_INFO, m_file_level = TORCHFEA_LOG_INFO;
        std::filesystem::path m_file_path;
        std::ofstream m_file;

        /// Initializes the native logger.
        Logger() = default;
        /// Writes a message to the enabled logging destinations.
        ///
        /// @param[in] p_level Severity of this log record.
        /// @param[in] p_name Registered name used for lookup.
        /// @param[in] p_message Text of the log record.
        void emit(int p_level, std::string_view p_name, std::string_view p_message);
    };
} // namespace torchfea
