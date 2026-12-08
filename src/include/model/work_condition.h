#pragma once

#include "interfaces.h"

#include <torch/types.h>

#include <map>
#include <optional>
#include <string>

namespace torchfea
{
    /// Captures load parameter tensors and the enabled state of named assembly objects.
    class WorkCondition : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "WorkCondition");

        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Load parameter tensors keyed by load name; tensor handles retain their graph.
        std::map<std::string, torch::Tensor> m_load_info;
        /// Instance activation flags keyed by instance name.
        std::map<std::string, std::optional<bool>> m_ins_enabled;
        /// Load activation flags keyed by load name.
        std::map<std::string, std::optional<bool>> m_load_enabled;
        /// Constraint activation flags keyed by constraint name.
        std::map<std::string, std::optional<bool>> m_constraint_enabled;
        /// Boundary activation flags keyed by boundary name.
        std::map<std::string, std::optional<bool>> m_boundary_enabled;
    };
} // namespace torchfea
