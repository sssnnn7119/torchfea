#include "utils/logger.h"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace torchfea
{
    Logger &Logger::instance()
    {
        static Logger logger;
        return logger;
    }

    void Logger::configure(int p_level, const std::filesystem::path &p_path, int p_file_level)
    {
        auto path = p_path.empty() ? p_path : std::filesystem::absolute(p_path);
        std::lock_guard lock(this->m_mutex);
        std::ofstream file;
        if (!path.empty())
        {
            file.open(path, std::ios::app);
            if (!file)
                throw std::runtime_error("Cannot open TorchFEA log file");
        }
        this->m_file = std::move(file);
        this->m_file_path = std::move(path);
        this->m_console_level = p_level;
        this->m_file_level = p_file_level;
        this->m_enabled = true;
        this->m_minimum.store(this->m_file.is_open() ? std::min(p_level, p_file_level) : p_level,
                        std::memory_order_relaxed);
    }

    void Logger::disable()
    {
        std::lock_guard lock(this->m_mutex);
        this->m_enabled = false;
        this->m_minimum.store(INT32_MAX, std::memory_order_relaxed);
        this->m_file = std::ofstream{};
        this->m_file_path.clear();
    }

    std::ofstream Logger::open_iteration_trace(const std::filesystem::path &p_path)
    {
        std::lock_guard lock(this->m_mutex);
        std::error_code error;
        const bool shared = this->m_file.is_open() && std::filesystem::equivalent(p_path, this->m_file_path, error);
        std::ofstream file(p_path, shared ? std::ios::app : std::ios::trunc);
        if (!file)
            throw std::runtime_error("Cannot open solver log");
        return file;
    }

    void Logger::emit(int p_level, std::string_view p_name, std::string_view p_message)
    {
        std::lock_guard lock(this->m_mutex);
        if (!this->m_enabled)
            return;
        const bool console = p_level >= this->m_console_level;
        const bool file = this->m_file.is_open() && p_level >= this->m_file_level;
        if (!console && !file)
            return;

        const auto now = std::chrono::system_clock::now();
        const auto seconds = std::chrono::floor<std::chrono::seconds>(now);
        const auto time = std::chrono::system_clock::to_time_t(seconds);
        std::tm local{};
#ifdef _WIN32
        localtime_s(&local, &time);
#else
        localtime_r(&time, &local);
#endif
        std::string level;
        switch (p_level)
        {
        case TORCHFEA_LOG_DEBUG:
            level = "DEBUG";
            break;
        case TORCHFEA_LOG_INFO:
            level = "INFO";
            break;
        case TORCHFEA_LOG_WARNING:
            level = "WARNING";
            break;
        case TORCHFEA_LOG_ERROR:
            level = "ERROR";
            break;
        case TORCHFEA_LOG_CRITICAL:
            level = "CRITICAL";
            break;
        default:
            level = "Level " + std::to_string(p_level);
        }
        std::ostringstream timestamp;
        timestamp << std::put_time(&local, "%Y-%m-%d %H:%M:%S");
        std::ostringstream label;
        label << " | " << std::left << std::setw(7) << level << " | ";
        if (console)
            std::clog << timestamp.str() << label.str() << p_message << std::endl;
        if (file)
            this->m_file << timestamp.str() << ',' << std::setfill('0') << std::setw(3)
                   << std::chrono::duration_cast<std::chrono::milliseconds>(now - seconds).count()
                   << label.str() << p_name << " | " << p_message << std::endl;
    }
} // namespace torchfea
