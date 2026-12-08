#pragma once

#include "model/obj_base.h"

namespace torchfea
{
    /// A point with three translational and three rotational coordinates.
    class ReferencePoint : public BaseObj
    {
      public:
        /// Constructs the ReferencePoint from the supplied model data.
        ///
        /// @param[in] p_node Global coordinates [3] of the undeformed reference point.
        explicit ReferencePoint(torch::Tensor p_node = {});
        /// Reports the Python class name used for automatic registry keys.
        ///
        /// @return Original class name, with static storage duration.
        std::string_view class_name() const noexcept override
        {
            return "ReferencePoint";
        }
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Global coordinates [3] of the undeformed reference point.
        torch::Tensor m_node;
    };
} // namespace torchfea
