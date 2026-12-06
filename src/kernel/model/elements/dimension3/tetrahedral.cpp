#include "model/elements/dimension3/tetrahedral.h"

namespace torchfea
{
    C3D4::C3D4(const ElementBlock &p_block, const Tensor &p_reference,
               const std::optional<MaterialRegion> &p_region)
        : Element3D(rule(), p_block, p_reference, p_region)
    {
    }

    const ReferenceCell &C3D4::rule()
    {
        static const ReferenceCell cell{3,
                                        {{1, -1, -1, -1}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}},
                                        {{0.25, 0.25, 0.25}},
                                        {0.16666666666666666},
                                        {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}},
                                        ReferenceCell::Mapping::affine_tetrahedron};
        return cell;
    }

    C3D10::C3D10(const ElementBlock &p_block, const Tensor &p_reference,
                 const std::optional<MaterialRegion> &p_region)
        : Element3D(rule(), p_block, p_reference, p_region)
    {
    }

    const ReferenceCell &C3D10::rule()
    {
        static const ReferenceCell cell{
            3,
            {{1, -3, -3, -3, 4, 4, 4, 2, 2, 2},
             {0, -1, 0, 0, 0, 0, 0, 2, 0, 0},
             {0, 0, -1, 0, 0, 0, 0, 0, 2, 0},
             {0, 0, 0, -1, 0, 0, 0, 0, 0, 2},
             {0, 4, 0, 0, -4, 0, -4, -4, 0, 0},
             {0, 0, 0, 0, 4, 0, 0, 0, 0, 0},
             {0, 0, 4, 0, -4, -4, 0, 0, -4, 0},
             {0, 0, 0, 4, 0, -4, -4, 0, 0, -4},
             {0, 0, 0, 0, 0, 0, 4, 0, 0, 0},
             {0, 0, 0, 0, 0, 4, 0, 0, 0, 0}},
            {{0.1381966, 0.1381966, 0.1381966},
             {0.5854102, 0.1381966, 0.1381966},
             {0.1381966, 0.5854102, 0.1381966},
             {0.1381966, 0.1381966, 0.5854102}},
            {0.041666666666666664, 0.041666666666666664, 0.041666666666666664, 0.041666666666666664},
            {{0, 2, 1, 6, 5, 4}, {0, 1, 3, 4, 8, 7}, {1, 2, 3, 5, 9, 8}, {0, 3, 2, 7, 9, 6}}};
        return cell;
    }
} // namespace torchfea
