#include "logging.h"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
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

    bool show_iteration_progress()
    {
        const std::lock_guard lock(log_mutex);
        return !console_level || *console_level <= LogLevel::info;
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
        static constexpr std::string_view names[]{"DEBUG", "INFO", "WARNING", "ERROR"};
        const auto index = static_cast<std::size_t>(p_level);
        const auto level = index < std::size(names) ? names[index] : "UNKNOWN";
        std::ostringstream line;
        line << std::put_time(&date, "%Y-%m-%d %H:%M:%S") << " | " << level << " | "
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
