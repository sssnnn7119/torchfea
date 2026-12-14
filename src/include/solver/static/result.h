#pragma once

#include "assembly/work_condition.h"

#include <filesystem>
#include <string>

namespace torchfea
{
    /// Accepted state of one solve step.
    struct StaticResult
    {
        WorkCondition m_work_condition;                ///< Detached target inputs, even for a skipped step.
        torch::Tensor m_gc;                            ///< Last accepted reduced coordinates on CPU.
        bool m_converged = false;                      ///< True when the target is reached.
        double m_factor = 0.;                          ///< Accepted fraction of parent-to-target loading.
        std::string m_backend = "not_run";             ///< Final Newton backend for this work condition.
        torch::Device m_execution_device{torch::kCPU}; ///< Worker device, meaningful for executed steps.

        /// Saves the target condition and the accepted state without derived data.
        ///
        /// @param[in] p_path Destination result archive.
        void save(const std::filesystem::path &p_path) const;

        /// Reads one static result without constructing an assembly.
        ///
        /// @param[in] p_path Source result archive.
        /// @return Target and accepted state with CPU tensors.
        static StaticResult load(const std::filesystem::path &p_path);
    };
} // namespace torchfea
