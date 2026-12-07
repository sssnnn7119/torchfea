#pragma once
#include "interfaces.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace torchfea
{
    class Assembly;

    /// Shares coordinate setup, timing and progress formatting across solvers.
    class BaseSolver : public Serializable
    {
      public:
        /// Binds the solver to the model it will use for subsequent solves.
        /// @param[in] assembly Model kept alive by the analysis controller throughout the solve.
        void initialize(const Assembly &assembly);
        /// Collects persistent solver attributes before any derived settings are added.
        /// @return Empty base fields.
        std::map<std::string, c10::IValue> _serialize() const override;

      protected:
        std::optional<std::reference_wrapper<const Assembly>> assembly; ///< Model bound for the solve.
        using SolverClock = std::chrono::steady_clock;

        struct IterationColumn
        {
            std::string_view m_title;
            std::string_view m_value;
            std::size_t m_width;
        };

        /// Counts the independent generalized coordinates of a compiled assembly.
        /// @param[in] p_assembly Placed model with its active constraints.
        /// @return Number of active reduced degrees of freedom.
        static int reduced_size(const Assembly &p_assembly);
        /// Returns the elapsed time in seconds between two solver events.
        /// @param[in] p_start Starting time point.
        /// @param[in] p_end Ending time point.
        static double elapsed(SolverClock::time_point p_start, SolverClock::time_point p_end);
        /// Formats a solver value in fixed-point notation.
        /// @param[in] p_value Value to format.
        /// @param[in] p_precision Digits after the decimal point.
        static std::string fixed_decimal(double p_value, int p_precision = 2);
        /// Formats a solver value in scientific notation with four decimal places.
        /// @param[in] p_value Value to format.
        static std::string scientific_decimal(double p_value);
        /// Prints the iteration columns, replacing the previous table after the first row.
        /// @param[in] p_iteration One-based nonlinear iteration number.
        /// @param[in] p_columns Titles, formatted values and widths for the current table.
        static void print_iteration_row(int64_t p_iteration, std::initializer_list<IterationColumn> p_columns);
    };
} // namespace torchfea
