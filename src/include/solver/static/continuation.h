#pragma once
namespace torchfea
{
    struct Continuation
    {
        double m_initial = 1, m_maximum = 1, m_minimum = 1e-4;
        double m_cutback = 0.5, m_growth = 1.5;
        int m_max_cutbacks = 12;
        /// Checks the continuation settings for inconsistent limits.
        void validate() const;
    };
} // namespace torchfea
