#pragma once

#include "interfaces.h"

#include <torch/types.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace torchfea
{
    /// Abstract result base whose concrete types enumerate their retained tensor attributes.
    class BaseResult : public TensorTraversable
    {
      public:
        /// Releases a result through its polymorphic base.
        ~BaseResult() override = default;
        /// Saves a result when implemented by its concrete type.
        ///
        /// @param[in] p_path Destination file.
        virtual void save(const std::filesystem::path &p_path) const {}
        /// Loads a result through its concrete class.
        ///
        /// @param[in] p_path Source file.
        /// @return Empty handle for the base implementation.
        static std::shared_ptr<BaseResult> load(const std::filesystem::path &p_path)
        {
            return {};
        }

        /// Reduced coordinate vector [n_free] in the order of the active masks.
        torch::Tensor m_GC;
        /// Whether the requested final load factor was reached.
        bool m_converged = false;
        /// Optional model identity associated with the result.
        std::optional<std::string> m_model_hash;
        /// Optional identity for checking result compatibility.
        std::optional<std::string> m_compatibility_hash;
    };
} // namespace torchfea
