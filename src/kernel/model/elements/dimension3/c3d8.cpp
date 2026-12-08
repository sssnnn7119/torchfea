#include "model/elements/dimension3/c3d8.h"
#include <cmath>
namespace torchfea
{
    ElementClassData &C3D8::class_data()
    {
        static ElementClassData cls;
        [[maybe_unused]] static const bool initialized = [] {
            cls.m_shape_function = {
                torch::tensor({{0.125, -0.125, -0.125, -0.125, 0.125, 0.125, 0.125,  0.0, 0.0, 0.0,
                                0.0,   0.0,    0.0,    0.0,    0.0,   0.0,   -0.125, 0.0, 0.0, 0.0},
                               {0.125, 0.125, -0.125, -0.125, -0.125, 0.125, -0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,   0.0,    0.0,    0.0,    0.0,   0.125,  0.0, 0.0, 0.0},
                               {0.125, 0.125, 0.125, -0.125, 0.125, -0.125, -0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,   0.0,   0.0,    0.0,   0.0,    -0.125, 0.0, 0.0, 0.0},
                               {0.125, -0.125, 0.125, -0.125, -0.125, -0.125, 0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,    0.0,   0.0,    0.0,    0.0,    0.125, 0.0, 0.0, 0.0},
                               {0.125, -0.125, -0.125, 0.125, 0.125, -0.125, -0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,    0.0,    0.0,   0.0,   0.0,    0.125,  0.0, 0.0, 0.0},
                               {0.125, 0.125, -0.125, 0.125, -0.125, -0.125, 0.125,  0.0, 0.0, 0.0,
                                0.0,   0.0,   0.0,    0.0,   0.0,    0.0,    -0.125, 0.0, 0.0, 0.0},
                               {0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.125, 0.0, 0.0, 0.0},
                               {0.125, -0.125, 0.125, 0.125, -0.125, 0.125, -0.125, 0.0, 0.0, 0.0,
                                0.0,   0.0,    0.0,   0.0,   0.0,    0.0,   -0.125, 0.0, 0.0, 0.0}},
                              torch::kDouble)};
            cls.m_num_nodes_per_elem = m_num_nodes_per_elem;
            cls.m_num_surfaces = m_num_surfaces;
            cls.m_num_gaussian = m_num_gaussian;
            cls.m_gaussian_weight_ref = torch::ones(8, torch::kDouble);
            const auto _p = 1.0 / std::sqrt(3.0);
            cls.m_gaussian_coordinates = torch::tensor({{-_p, -_p, -_p},
                                                        {_p, -_p, -_p},
                                                        {_p, _p, -_p},
                                                        {-_p, _p, -_p},
                                                        {-_p, -_p, _p},
                                                        {_p, -_p, _p},
                                                        {_p, _p, _p},
                                                        {-_p, _p, _p}},
                                                       torch::kDouble);
            static constexpr int64_t face_0[] = {0, 3, 2, 1};
            static constexpr int64_t face_1[] = {4, 5, 6, 7};
            static constexpr int64_t face_2[] = {0, 1, 5, 4};
            static constexpr int64_t face_3[] = {1, 2, 6, 5};
            static constexpr int64_t face_4[] = {2, 3, 7, 6};
            static constexpr int64_t face_5[] = {0, 4, 7, 3};
            static constexpr at::IntArrayRef surfaceid_map[] = {face_0, face_1, face_2,
                                                                face_3, face_4, face_5};
            cls.m_surfaceid_map = surfaceid_map;
            init_subclass(cls);
            return true;
        }();
        return cls;
    }
    C3D8::C3D8(torch::Tensor p_elems_index, torch::Tensor p_elems)
        : Element_3D(p_elems_index, p_elems, class_data())
    {
    }
} // namespace torchfea
