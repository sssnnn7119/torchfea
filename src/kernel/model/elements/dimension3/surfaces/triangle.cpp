#include "model/elements/dimension3/surfaces/triangle.h"

namespace torchfea
{
    T3::T3() : BaseSurface(T3::rule()) {}

    const ReferenceCell &T3::rule()
    {
        static const ReferenceCell cell{2,
                                        {{1, -1, -1}, {0, 1, 0}, {0, 0, 1}},
                                        {{0.3333333333333333, 0.3333333333333333, 0}},
                                        {0.5},
                                        {{0, 1, 2}}};
        return cell;
    }

    T6::T6() : BaseSurface(T6::rule()) {}

    const ReferenceCell &T6::rule()
    {
        static const ReferenceCell cell{2,
                                        {{1, -3, -3, 4, 2, 2},
                                         {0, -1, 0, 0, 2, 0},
                                         {0, 0, -1, 0, 0, 2},
                                         {0, 4, 0, -4, -4, 0},
                                         {0, 0, 0, 4, 0, 0},
                                         {0, 0, 4, -4, 0, -4}},
                                        {{0.16666666666666666, 0.16666666666666666, 0},
                                         {0.6666666666666666, 0.16666666666666666, 0},
                                         {0.16666666666666666, 0.6666666666666666, 0}},
                                        {0.16666666666666666, 0.16666666666666666, 0.16666666666666666},
                                        {{0, 3, 5}, {1, 4, 3}, {2, 5, 4}, {3, 4, 5}}};
        return cell;
    }
} // namespace torchfea
