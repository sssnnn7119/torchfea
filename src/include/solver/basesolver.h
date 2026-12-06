#pragma once

namespace torchfea
{
    class Assembly;

    /// Shares the reduced-coordinate setup used by the static and dynamic solvers.
    class BaseSolver
    {
      protected:
        /// Counts the independent generalized coordinates of a compiled assembly.
        /// @param[in] p_assembly Placed model with its active constraints.
        /// @return Number of active reduced degrees of freedom.
        static int reduced_size(const Assembly &p_assembly);
    };
} // namespace torchfea
