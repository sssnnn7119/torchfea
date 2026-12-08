#pragma once
#include "interfaces.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <functional>
#include <optional>
#include <memory>
#include <iosfwd>
#include <string>
#include <string_view>

namespace torchfea
{
    class Assembly;
    class StaticResult;

    /// Shares coordinate setup, timing and progress formatting across solvers.
    class BaseSolver : public Serializable
    {
      public:
        /// Copies a configured solver without sharing its mutable iteration state.
        virtual std::unique_ptr<BaseSolver> clone() const = 0;
        /// Solves the bound model through the concrete solver implementation.
        /// @param[in,out] p_analysis Initialized model for this solve.
        /// @param[in] p_GC0 Optional starting generalized coordinates.
        /// @param[in] p_log Optional borrowed iteration stream.
        /// @return Equilibrium result produced by the concrete solver.
        virtual StaticResult solve(Assembly &p_analysis, const at::Tensor &p_GC0 = {},
                                    std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt) const = 0;
        /// Binds the solver to the model it will use for subsequent solves.
        /// @param[in] p_assembly Model kept alive by the analysis controller throughout the solve.
        void initialize(const Assembly &p_assembly);
        /// Collects persistent solver attributes before any derived settings are added.
        /// @return Empty base fields.
        Fields _serialize() const override;

      protected:
        std::optional<std::reference_wrapper<const Assembly>> m_assembly; ///< Model bound for the solve.
        using SolverClock = std::chrono::steady_clock;

        struct IterationColumn
        {
            std::string_view m_title;
            std::string_view m_value;
            std::size_t m_width;
        };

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
