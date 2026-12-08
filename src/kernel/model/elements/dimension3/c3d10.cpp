#include "model/elements/dimension3/c3d10.h"
namespace torchfea
{
    ElementClassData &C3D10::class_data()
    {
        static ElementClassData cls;
        [[maybe_unused]] static const bool initialized = [] {
            cls.m_shape_function = {torch::tensor({{1.0, -3.0, -3.0, -3.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0},
                                                   {0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0},
                                                   {0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0},
                                                   {0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0},
                                                   {0.0, 4.0, 0.0, 0.0, -4.0, 0.0, -4.0, -4.0, 0.0, 0.0},
                                                   {0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0},
                                                   {0.0, 0.0, 4.0, 0.0, -4.0, -4.0, 0.0, 0.0, -4.0, 0.0},
                                                   {0.0, 0.0, 0.0, 4.0, 0.0, -4.0, -4.0, 0.0, 0.0, -4.0},
                                                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0},
                                                   {0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0}},
                                                  torch::kDouble)};
            cls.m_num_nodes_per_elem = m_num_nodes_per_elem;
            cls.m_num_gaussian = m_num_gaussian;
            cls.m_gaussian_weight_ref =
                torch::tensor({1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0}, torch::kDouble);
            cls.m_gaussian_coordinates = torch::tensor({{0.1381966, 0.1381966, 0.1381966},
                                                        {0.5854102, 0.1381966, 0.1381966},
                                                        {0.1381966, 0.5854102, 0.1381966},
                                                        {0.1381966, 0.1381966, 0.5854102}},
                                                       torch::kDouble);
            cls.m_num_surfaces = m_num_surfaces;
            static constexpr int64_t face_0[] = {0, 2, 1, 6, 5, 4};
            static constexpr int64_t face_1[] = {0, 1, 3, 4, 8, 7};
            static constexpr int64_t face_2[] = {1, 2, 3, 5, 9, 8};
            static constexpr int64_t face_3[] = {0, 3, 2, 7, 9, 6};
            static constexpr at::IntArrayRef surfaceid_map[] = {face_0, face_1, face_2, face_3};
            cls.m_surfaceid_map = surfaceid_map;
            init_subclass(cls);
            return true;
        }();
        return cls;
    }
    C3D10::C3D10(torch::Tensor p_elems_index, torch::Tensor p_elems)
        : Element_3D(p_elems_index, p_elems, class_data())
    {
    }
} // namespace torchfea
