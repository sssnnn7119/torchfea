#include "solver/iteration_output.h"
#include "utils/logger.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <locale>

namespace torchfea
{
    namespace
    {
        /// Pads a table entry on both sides as in Python's centered format.
        ///
        /// @param[in] p_text Text.
        /// @param[in] p_width Width.
        /// @return Text centered within the requested field width.
        std::string center(std::string_view p_text, size_t p_width)
        {
            const auto padding = std::max(p_width, p_text.size()) - p_text.size();
            return std::string(padding / 2, ' ') + std::string(p_text) +
                   std::string(padding - padding / 2, ' ');
        }
    } // namespace

    double elapsed(SolverClock::time_point p_start, SolverClock::time_point p_end)
    {
        return std::chrono::duration<double>(p_end - p_start).count();
    }

    std::string fixed_decimal(double p_value, int p_precision)
    {
        std::ostringstream output;
        output.imbue(std::locale::classic());
        output << std::fixed << std::setprecision(p_precision) << p_value;
        return output.str();
    }

    std::string scientific_decimal(double p_value)
    {
        if (std::isnan(p_value))
            return "nan";
        std::ostringstream output;
        output.imbue(std::locale::classic());
        output << std::scientific << std::setprecision(4) << p_value;
        return output.str();
    }

    void print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                         std::optional<double> p_delta_energy, double p_error,
                         const std::array<double, 4> &p_times)
    {
        const bool is_static = p_delta_energy.has_value();
        std::string header, row;
        auto column = [&](std::string_view p_title, const std::string &p_value, size_t p_width) {
            header += center(p_title, p_width);
            row += center(p_value, p_width);
        };
        const auto alpha = fixed_decimal(p_alpha), total = fixed_decimal(p_total);
        const auto energy = scientific_decimal(p_energy), error = scientific_decimal(p_error);
        const auto delta = is_static ? scientific_decimal(*p_delta_energy) : std::string{};
        const auto assemble = fixed_decimal(p_times[0]), linear = fixed_decimal(p_times[1]);
        const auto search = fixed_decimal(p_times[2]), step = fixed_decimal(p_times[3]);
        column("iter", std::to_string(p_iteration), 8);
        column("alpha", alpha, 8);
        column("total", total, is_static ? 8 : 15);
        column("energy", energy, 15);
        if (is_static)
            column("delta_energy", delta, 15);
        column("error", error, 15);
        const size_t width = is_static ? 10 : 15;
        column(is_static ? "Ktime" : "assemble", assemble, width);
        column(is_static ? "linear" : "linearEQ", linear, width);
        column(is_static ? "search" : "line search", search, width);
        column("step", step, width);
        const std::string prefix = p_iteration > 1 ? "\033[1A\033[1A\033[K" : "";
        std::cout << (prefix + header + '\n' + row + '\n') << std::flush;
        if (is_static)
            Logger::instance().write(
                TORCHFEA_LOG_DEBUG, "torchfea.solver.static.solver", "iter:", p_iteration, ", alpha:", alpha,
                ", total_time:", total, ", energy:", energy, ", delta_energy:", delta, ", error:", error,
                ", Ktime:", assemble, ", linear:", linear, ", search:", search, ", step:", step);
    }
} // namespace torchfea
