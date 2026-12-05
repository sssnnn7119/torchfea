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
    ///
    /// @param[in] p_start Starting index or integration time.
    /// @param[in] p_end End time of integration.
    /// @return Wall-clock duration in seconds between two solver events.
    double elapsed(SolverClock::time_point p_start, SolverClock::time_point p_end);

    /// Formats a solver value with the fixed precision used in progress reports.
    ///
    /// @param[in] p_value Value.
    /// @param[in] p_precision Number of digits used when formatting output.
    /// @return Fixed decimal.
    std::string fixed_decimal(double p_value, int p_precision = 2);

    /// Formats a solver value in scientific notation with four decimal places.
    ///
    /// @param[in] p_value Value.
    /// @return Scientific decimal.
    std::string scientific_decimal(double p_value);

    /// Prints the Newton iteration table and emits the corresponding static DEBUG record.
    /// A present energy difference selects the static table. Times are assembly, linear solve,
    /// line search and complete step durations in seconds.
    ///
    /// @param[in] p_iteration Current nonlinear iteration number.
    /// @param[in] p_alpha Alpha.
    /// @param[in] p_total Total.
    /// @param[in] p_energy Energy.
    /// @param[in] p_delta_energy Delta energy.
    /// @param[in] p_error Error.
    /// @param[in] p_times Times.
    void print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                         std::optional<double> p_delta_energy, double p_error,
                         const std::array<double, 4> &p_times);
} // namespace torchfea
