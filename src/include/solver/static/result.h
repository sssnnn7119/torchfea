#pragma once

#include "assembly/work_condition.h"

#include <filesystem>
#include <string>

namespace torchfea
{
    /// One step status with equilibrium data on convergence.
    struct StaticResult
    {
        WorkCondition m_work_condition;                ///< Name for each step, detached target inputs on convergence.
        torch::Tensor m_gc;                            ///< Converged reduced coordinates on CPU, undefined otherwise.
        bool m_converged = false;                      ///< True when the target is reached.
        std::string m_backend = "not_run";             ///< Final Newton backend for this work condition.
        torch::Device m_execution_device{torch::kCPU}; ///< Worker device, meaningful for executed steps.
        std::string m_model_hash;                      ///< Identity of the model used for this solve.

        /// Saves a converged equilibrium. Failed and skipped steps leave the destination untouched.
        ///
        /// @param[in] p_path Destination result archive.
        void save(const std::filesystem::path &p_path) const;

        /// Reads a converged equilibrium without constructing an assembly.
        ///
        /// @param[in] p_path Source result archive.
        /// @return Target loads and equilibrium displacement on CPU.
        static StaticResult load(const std::filesystem::path &p_path);
    };
} // namespace torchfea
