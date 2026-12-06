#pragma once
#include "solver/baseresult.h"
#include "utils/tensor.h"

namespace torchfea
{
    /// Holds the sampled time histories of the independent generalized coordinates.
    struct DynamicResult : BaseResult
    {
        std::vector<Tensor> m_coordinates, m_velocities, m_accelerations;
        std::vector<double> m_times;
    };

    /// Returns the dynamic states and the time at which sampling resumes.
    struct ExplicitResult
    {
        DynamicResult m_history;
        double m_next_storage;
    };
} // namespace torchfea
