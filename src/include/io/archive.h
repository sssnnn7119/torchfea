#pragma once
#include "torchfea.h"
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace torchfea
{
    class FEAController;
    class StaticResult;
    /// JSON value tree and referenced array buffers borrowed until the write returns.
    struct ArchiveRecordInput
    {
        std::string_view m_document;
        std::span<const torchfea_bytes> m_arrays;
    };
    /// Writes a standalone result that has no underlying solver handle.
    /// @param[in] p_path Archive destination.
    /// @param[in] p_record Versioned metadata and numerical array payloads.
    void write_archive_record(const std::filesystem::path &p_path, const ArchiveRecordInput &p_record);
    /// Reads the descriptor and its buffers from an existing NPZ.
    /// @param[in] p_path Archive source.
    /// @return Descriptor followed by raw arrays. Empty when the record is absent.
    std::vector<std::string> read_archive_record(const std::filesystem::path &p_path);
    /// Reads a native source snapshot from a model archive.
    /// @param[in] p_path Archive source.
    /// @return Source bytes when present and stored as a native byte array.
    std::optional<std::string> archive_source(const std::filesystem::path &p_path);

    /// Archives a model in the native NPZ format.
    /// @param[in] p_model Model with its original mesh definition and analysis configuration.
    /// @param[in] p_path Output archive path.
    /// @param[in] p_include_source Stores the C++ source snapshot alongside the inputs.
    /// @param[in] p_record Optional editable definition to commit with the model.
    void save_model_archive(const FEAController &p_model, const std::filesystem::path &p_path,
                            bool p_include_source, const ArchiveRecordInput *p_record = nullptr);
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
    /// @param[in] p_record Optional identities and editable load state to commit with the result.
    void save_result_archive(const StaticResult &p_result, const std::filesystem::path &p_path,
                             const ArchiveRecordInput *p_record = nullptr);
} // namespace torchfea
