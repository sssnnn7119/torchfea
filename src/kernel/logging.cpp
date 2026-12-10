#include "logging.h"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace torchfea
{
    namespace
    {
        std::mutex log_mutex;
        std::ofstream log_file;
        std::optional<LogLevel> console_level;
        LogLevel file_level = LogLevel::info;

        const char *level_name(const LogLevel p_level)
        {
            switch (p_level)
            {
                case LogLevel::debug:
                    return "DEBUG";
                case LogLevel::info:
                    return "INFO";
                case LogLevel::warning:
                    return "WARNING";
                case LogLevel::error:
                    return "ERROR";
            }
            return "UNKNOWN";
        }
    }  // namespace

    void enable_logging(const LogLevel p_level,
                        const std::optional<std::filesystem::path> &p_log_file,
                        const LogLevel p_file_log_level)
    {
        const std::lock_guard lock(log_mutex);
        std::ofstream file;
        if (p_log_file)
        {
            file.open(*p_log_file, std::ios::app);
            if (!file)
            {
                throw std::runtime_error("Cannot open TorchFEA log file: " + p_log_file->string());
            }
        }
        log_file = std::move(file);
        console_level = p_level;
        file_level = p_file_log_level;
    }

    void log_message(const LogLevel p_level, const std::string_view p_message)
    {
        const std::lock_guard lock(log_mutex);
        const bool to_console = console_level && p_level >= *console_level;
        const bool to_file = log_file.is_open() && p_level >= file_level;
        if (!to_console && !to_file)
        {
            return;
        }
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm date{};
#ifdef _WIN32
        localtime_s(&date, &now);
#else
        localtime_r(&now, &date);
#endif
        std::ostringstream line;
        line << std::put_time(&date, "%Y-%m-%d %H:%M:%S") << " | " << level_name(p_level) << " | "
             << p_message << '\n';
        const auto record = line.str();
        if (to_console)
        {
            std::clog << record << std::flush;
        }
        if (to_file)
        {
            log_file << record << std::flush;
        }
    }
}  // namespace torchfea
