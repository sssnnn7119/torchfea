#pragma once
#include <filesystem>
namespace torchfea
{
    class FEAController;
    class StaticResult;
    /// Archives a model in the native NPZ format.
    /// @param[in] p_model Model with its original mesh definition and analysis configuration.
    /// @param[in] p_path Output archive path.
    /// @param[in] p_include_source Stores the C++ source snapshot alongside the inputs.
    void save_model_archive(const FEAController &p_model, const std::filesystem::path &p_path,
                            bool p_include_source);
    /// Restores a native NPZ model.
    /// @param[in] p_path Existing model archive.
    /// @return Independently owned analysis configuration.
    FEAController load_model_archive(const std::filesystem::path &p_path);
    /// Reads a converged native result without an in-memory solver factorization.
    /// @param[in] p_path Native result archive.
    /// @return Owned equilibrium fields and diagnostics.
    StaticResult load_result_archive(const std::filesystem::path &p_path);
    /// Writes displacement and equilibrium diagnostics to an NPZ archive.
    /// @param[in] p_result Converged solution.
    /// @param[in] p_path Output archive path.
    void save_result_archive(const StaticResult &p_result, const std::filesystem::path &p_path);
} // namespace torchfea
