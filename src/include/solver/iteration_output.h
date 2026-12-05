#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace torchfea
{
    using SolverClock = std::chrono::steady_clock;

    /// Returns the wall-clock duration in seconds between two solver events.
    double elapsed(SolverClock::time_point p_start, SolverClock::time_point p_end);

    /// Formats a solver value with the fixed precision used in progress reports.
    std::string fixed_decimal(double p_value, int p_precision = 2);

    /// Formats a solver value in scientific notation with four decimal places.
    std::string scientific_decimal(double p_value);

    /// Prints the Newton iteration table and emits the corresponding static DEBUG record.
    /// A present energy difference selects the static table. Times are assembly, linear solve,
    /// line search and complete step durations in seconds.
    void print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                         std::optional<double> p_delta_energy, double p_error,
                         const std::array<double, 4> &p_times);
} // namespace torchfea
