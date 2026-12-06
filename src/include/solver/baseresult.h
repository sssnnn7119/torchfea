#pragma once

namespace torchfea
{
    /// Records diagnostics common to static and dynamic solver results.
    struct BaseResult
    {
        double m_total_time = 0;
    };
} // namespace torchfea
