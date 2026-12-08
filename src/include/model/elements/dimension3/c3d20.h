#pragma once
#include "model/elements/dimension3/element_3d.h"
namespace torchfea
{
    /// 20-node quadratic hexahedron volume element.
    class C3D20 : public Element_3D
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Element_3D::m_archive_name, "C3D20");

        /// Constructs a C3D20 block from element tags and connectivity.
        ///
        /// @param[in] p_elems_index Element tags in connectivity row order.
        /// @param[in] p_elems Zero-based node indices [element, local node].
        C3D20(torch::Tensor p_elems_index, torch::Tensor p_elems);
        /// Number of nodes in one element.
        static constexpr int64_t m_num_nodes_per_elem = 20;
        /// Number of faces per volume element.
        static constexpr int64_t m_num_surfaces = 6;
        /// Number of quadrature points per element.
        static constexpr int64_t m_num_gaussian = 27;

      private:
        /// Returns this type's shared reference element.
        ///
        /// @return Reference element data shared by all instances of this element type.
        static ElementClassData &class_data();
    };
} // namespace torchfea
