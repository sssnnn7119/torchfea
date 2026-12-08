#pragma once

#include "interfaces.h"
#include <torch/types.h>
#include <memory>
#include <optional>
#include <string_view>

namespace torchfea
{
    /// Base for assembly objects that occupy a block of redundant generalized coordinates.
    class BaseObj : public Serializable
    {
      public:
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        virtual std::string_view class_name() const noexcept
        {
            return "BaseObj";
        }
        /// Records the full-coordinate block allocated to this object.
        ///
        /// @param[in] p_index Zero-based index allocated to this object's coordinate block.
        virtual void set_RGC_index(int64_t p_index);
        /// Updates the per-block masks for this object's coordinate requirements.
        ///
        /// @param[in,out] p_RGC_remain_index Per-block Boolean masks marking retained degrees of
        ///     freedom.
        /// @return The supplied masks, after applying this object's requirements.
        virtual std::vector<torch::Tensor> &set_required_DoFs(
            std::vector<torch::Tensor> &p_RGC_remain_index) const;
        /// Applies this object's kinematic prescription to the full coordinate blocks.
        ///
        /// @param[in,out] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        /// @return The supplied full coordinate blocks with dependent coordinates rebuilt.
        virtual std::vector<torch::Tensor> &modify_RGC(std::vector<torch::Tensor> &p_RGC) const;
        /// Binds the object to its model and initializes its coordinate indices.
        ///
        /// @param[in] p_assembly Assembly that owns the model registries and coordinate layout.
        virtual void initialize(class Assembly &p_assembly);
        /// Updates the active state at the supplied full coordinates.
        ///
        /// @param[in] p_RGC Full coordinate blocks in assembly order, with nodal blocks [n, 3] and
        ///     reference blocks [6].
        virtual void reinitialize(const std::vector<torch::Tensor> &p_RGC);
        /// Shape requested when allocating this object's coordinate block.
        std::vector<int64_t> m_RGC_requirements{0};
        /// Zero-based index of this object's full coordinate block, or -1 before allocation.
        int64_t m_RGC_index = -1;
        /// Global offset of the first coordinate in this object's block.
        int64_t m_index_start = -1;
        /// Whether the object contributes to the active work condition. An unset flag defaults to true
        ///     during initialization.
        std::optional<bool> m_enabled = true;

      protected:
        /// Assembly that owns the model registries and coordinate layout.
        std::weak_ptr<class Assembly> m_assembly;
        /// Obtains the assembly that initialized this object.
        ///
        /// @return A checked reference to the live parent assembly.
        std::shared_ptr<class Assembly> assembly() const;
    };
} // namespace torchfea
