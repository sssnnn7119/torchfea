#pragma once
#include "model/elements/dimension3/element_3d.h"
namespace torchfea
{
    class C3D8 : public Element_3D
    {
      public:
        /// Constructs a C3D8 block from element tags and connectivity.
        C3D8(torch::Tensor p_elems_index, torch::Tensor p_elems);
        static constexpr int64_t m_num_nodes_per_elem = 8;
        static constexpr int64_t m_num_surfaces = 6;
        static constexpr int64_t m_num_gaussian = 8;

      private:
        /// Returns this type's shared reference element.
        static ElementClassData &class_data();
    };
} // namespace torchfea
