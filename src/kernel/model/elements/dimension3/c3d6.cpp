#include "model/elements/dimension3/c3d6.h"
#include <cmath>
namespace torchfea
{
    ElementClassData &C3D6::class_data()
    {
        static ElementClassData cls;
        [[maybe_unused]] static const bool initialized = [] {
            cls.m_shape_function = {torch::tensor({{0.5, -0.5, -0.5, -0.5, 0.0, 0.5, 0.5},
                                                   {0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5},
                                                   {0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0},
                                                   {0.5, -0.5, -0.5, 0.5, 0.0, -0.5, -0.5},
                                                   {0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5},
                                                   {0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0}},
                                                  torch::kDouble)};
            cls.m_num_nodes_per_elem = m_num_nodes_per_elem;
            cls.m_num_gaussian = m_num_gaussian;
            cls.m_gaussian_weight_ref = torch::tensor({1.0 / 2.0, 1.0 / 2.0}, torch::kDouble);
            cls.m_gaussian_coordinates = torch::tensor(
                {{1.0 / 3.0, 1.0 / 3.0, 1.0 / std::sqrt(3.0)}, {1.0 / 3.0, 1.0 / 3.0, -1.0 / std::sqrt(3.0)}},
                torch::kDouble);
            cls.m_num_surfaces = m_num_surfaces;
            static constexpr int64_t face_0[] = {0, 2, 1};
            static constexpr int64_t face_1[] = {3, 4, 5};
            static constexpr int64_t face_2[] = {0, 1, 4, 3};
            static constexpr int64_t face_3[] = {1, 2, 5, 4};
            static constexpr int64_t face_4[] = {2, 0, 3, 5};
            static constexpr at::IntArrayRef surfaceid_map[] = {face_0, face_1, face_2, face_3, face_4};
            cls.m_surfaceid_map = surfaceid_map;
            init_subclass(cls);
            return true;
        }();
        return cls;
    }
    C3D6::C3D6(torch::Tensor p_elems_index, torch::Tensor p_elems)
        : Element_3D(p_elems_index, p_elems, class_data())
    {
    }
} // namespace torchfea
