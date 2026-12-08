#pragma once
#include "model/elements/dimension3/element_3d.h"
namespace torchfea
{
    class C3D4 : public Element_3D
    {
      public:
        /// Constructs a C3D4 block from element tags and connectivity.
        C3D4(torch::Tensor p_elems_index, torch::Tensor p_elems);
        static constexpr int64_t m_num_nodes_per_elem = 4;
        static constexpr int64_t m_num_gaussian = 1;
        static constexpr int64_t m_num_surfaces = 4;

      private:
        /// Returns this type's shared reference element.
        static ElementClassData &class_data();
    };
} // namespace torchfea
