// CAD entry points share the checked model handles and exception boundary in torchfea.cpp.
#ifdef TORCHFEA_HAS_CAD
#include "cad/occ.h"
#define TORCHFEA_CAD_CALL(...) return guard([&] { __VA_ARGS__ });
#else
#define TORCHFEA_CAD_CALL(...) return guard([] { throw std::runtime_error("CAD requires a TorchFEA build with the Open CASCADE and Gmsh SDKs."); });
#endif

torchfea_status torchfea_create_box(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, torchfea_handle_box **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_box{std::make_shared<torchfea::Box>(required(p_id), p_x, p_y, p_z, p_dx, p_dy, p_dz)};)
}
torchfea_status torchfea_create_wedge(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx, torchfea_handle_wedge **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_wedge{std::make_shared<torchfea::Wedge>(required(p_id), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_ltx)};)
}
torchfea_status torchfea_create_cylinder(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius, torchfea_handle_cylinder **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cylinder{std::make_shared<torchfea::Cylinder>(required(p_id), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius)};)
}
torchfea_status torchfea_create_sphere(const char *p_id, double p_x, double p_y, double p_z, double p_radius, torchfea_handle_sphere **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_sphere{std::make_shared<torchfea::Sphere>(required(p_id), p_x, p_y, p_z, p_radius)};)
}
torchfea_status torchfea_create_cone(const char *p_id, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2, torchfea_handle_cone **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cone{std::make_shared<torchfea::Cone>(required(p_id), p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius1, p_radius2)};)
}
torchfea_status torchfea_create_torus(const char *p_id, double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius, torchfea_handle_torus **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_torus{std::make_shared<torchfea::Torus>(required(p_id), p_x, p_y, p_z, p_major_radius, p_minor_radius)};)
}
torchfea_status torchfea_create_step_import(const char *p_id, const char *p_filename, const char *p_data, torchfea_handle_step_import **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_step_import{std::make_shared<torchfea::StepImport>(required(p_id), required(p_filename), required(p_data))};)
}
torchfea_status torchfea_create_fuse(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_fuse **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_fuse{std::make_shared<torchfea::Fuse>(required(p_id), required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_create_cut(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_cut **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cut{std::make_shared<torchfea::Cut>(required(p_id), required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_create_intersect(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_intersect **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_intersect{std::make_shared<torchfea::Intersect>(required(p_id), required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_create_fragment(const char *p_id, const char *p_object_id, const char *p_tool_id, torchfea_handle_fragment **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_fragment{std::make_shared<torchfea::Fragment>(required(p_id), required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_create_translate(const char *p_id, const char *p_input_id, double p_dx, double p_dy, double p_dz, torchfea_handle_translate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_translate{std::make_shared<torchfea::Translate>(required(p_id), required(p_input_id), p_dx, p_dy, p_dz)};)
}
torchfea_status torchfea_create_rotate(const char *p_id, const char *p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle, torchfea_handle_rotate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_rotate{std::make_shared<torchfea::Rotate>(required(p_id), required(p_input_id), p_x, p_y, p_z, p_ax, p_ay, p_az, p_angle)};)
}
torchfea_status torchfea_create_dilate(const char *p_id, const char *p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz, torchfea_handle_dilate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_dilate{std::make_shared<torchfea::Dilate>(required(p_id), required(p_input_id), p_x, p_y, p_z, p_sx, p_sy, p_sz)};)
}
torchfea_status torchfea_create_mirror(const char *p_id, const char *p_input_id, double p_a, double p_b, double p_c, double p_d, torchfea_handle_mirror **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_mirror{std::make_shared<torchfea::Mirror>(required(p_id), required(p_input_id), p_a, p_b, p_c, p_d)};)
}
torchfea_status torchfea_create_cad_set_definition(const char *p_name, const char *p_kind, const char *p_selector, torchfea_handle_cad_set_definition **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_set_definition{std::make_shared<torchfea::CADSetDefinition>(required(p_name), required(p_kind), required(p_selector))};)
}
torchfea_status torchfea_create_cad_history(torchfea_handle_cad_history **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_history{std::make_shared<torchfea::CADHistory>()};)
}
torchfea_status torchfea_create_cad_model(torchfea_handle_cad_model **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_model{std::make_shared<torchfea::CADModel>()};)
}
torchfea_status torchfea_destroy_cad_operation(torchfea_handle_cad_operation *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_primitive_operation(torchfea_handle_primitive_operation *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_box(torchfea_handle_box *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_wedge(torchfea_handle_wedge *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cylinder(torchfea_handle_cylinder *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_sphere(torchfea_handle_sphere *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cone(torchfea_handle_cone *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_torus(torchfea_handle_torus *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_step_import(torchfea_handle_step_import *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_boolean_operation(torchfea_handle_boolean_operation *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_fuse(torchfea_handle_fuse *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cut(torchfea_handle_cut *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_intersect(torchfea_handle_intersect *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_fragment(torchfea_handle_fragment *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_transform_operation(torchfea_handle_transform_operation *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_translate(torchfea_handle_translate *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_rotate(torchfea_handle_rotate *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_dilate(torchfea_handle_dilate *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_mirror(torchfea_handle_mirror *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cad_set_definition(torchfea_handle_cad_set_definition *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cad_history(torchfea_handle_cad_history *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_destroy_cad_model(torchfea_handle_cad_model *p_object)
{
    return torchfea_destroy_serializable(p_object);
}
torchfea_status torchfea_function_CADOperation_get_id(const torchfea_handle_cad_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::CADOperation>(p_object)->m_id, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_Box_get_x(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_x;)
}
torchfea_status torchfea_function_Box_set_x(const torchfea_handle_box *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Box_get_y(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_y;)
}
torchfea_status torchfea_function_Box_set_y(const torchfea_handle_box *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Box_get_z(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_z;)
}
torchfea_status torchfea_function_Box_set_z(const torchfea_handle_box *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Box_get_dx(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_dx;)
}
torchfea_status torchfea_function_Box_set_dx(const torchfea_handle_box *p_object, double p_dx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_dx = p_dx;)
}
torchfea_status torchfea_function_Box_get_dy(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_dy;)
}
torchfea_status torchfea_function_Box_set_dy(const torchfea_handle_box *p_object, double p_dy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_dy = p_dy;)
}
torchfea_status torchfea_function_Box_get_dz(const torchfea_handle_box *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Box>(p_object)->m_dz;)
}
torchfea_status torchfea_function_Box_set_dz(const torchfea_handle_box *p_object, double p_dz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Box>(p_object)->m_dz = p_dz;)
}
torchfea_status torchfea_function_Wedge_get_x(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_x;)
}
torchfea_status torchfea_function_Wedge_set_x(const torchfea_handle_wedge *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Wedge_get_y(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_y;)
}
torchfea_status torchfea_function_Wedge_set_y(const torchfea_handle_wedge *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Wedge_get_z(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_z;)
}
torchfea_status torchfea_function_Wedge_set_z(const torchfea_handle_wedge *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Wedge_get_dx(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_dx;)
}
torchfea_status torchfea_function_Wedge_set_dx(const torchfea_handle_wedge *p_object, double p_dx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_dx = p_dx;)
}
torchfea_status torchfea_function_Wedge_get_dy(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_dy;)
}
torchfea_status torchfea_function_Wedge_set_dy(const torchfea_handle_wedge *p_object, double p_dy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_dy = p_dy;)
}
torchfea_status torchfea_function_Wedge_get_dz(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_dz;)
}
torchfea_status torchfea_function_Wedge_set_dz(const torchfea_handle_wedge *p_object, double p_dz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_dz = p_dz;)
}
torchfea_status torchfea_function_Wedge_get_ltx(const torchfea_handle_wedge *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Wedge>(p_object)->m_ltx;)
}
torchfea_status torchfea_function_Wedge_set_ltx(const torchfea_handle_wedge *p_object, double p_ltx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Wedge>(p_object)->m_ltx = p_ltx;)
}
torchfea_status torchfea_function_Cylinder_get_x(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_x;)
}
torchfea_status torchfea_function_Cylinder_set_x(const torchfea_handle_cylinder *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Cylinder_get_y(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_y;)
}
torchfea_status torchfea_function_Cylinder_set_y(const torchfea_handle_cylinder *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Cylinder_get_z(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_z;)
}
torchfea_status torchfea_function_Cylinder_set_z(const torchfea_handle_cylinder *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Cylinder_get_dx(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_dx;)
}
torchfea_status torchfea_function_Cylinder_set_dx(const torchfea_handle_cylinder *p_object, double p_dx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_dx = p_dx;)
}
torchfea_status torchfea_function_Cylinder_get_dy(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_dy;)
}
torchfea_status torchfea_function_Cylinder_set_dy(const torchfea_handle_cylinder *p_object, double p_dy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_dy = p_dy;)
}
torchfea_status torchfea_function_Cylinder_get_dz(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_dz;)
}
torchfea_status torchfea_function_Cylinder_set_dz(const torchfea_handle_cylinder *p_object, double p_dz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_dz = p_dz;)
}
torchfea_status torchfea_function_Cylinder_get_radius(const torchfea_handle_cylinder *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cylinder>(p_object)->m_radius;)
}
torchfea_status torchfea_function_Cylinder_set_radius(const torchfea_handle_cylinder *p_object, double p_radius)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cylinder>(p_object)->m_radius = p_radius;)
}
torchfea_status torchfea_function_Sphere_get_x(const torchfea_handle_sphere *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Sphere>(p_object)->m_x;)
}
torchfea_status torchfea_function_Sphere_set_x(const torchfea_handle_sphere *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Sphere>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Sphere_get_y(const torchfea_handle_sphere *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Sphere>(p_object)->m_y;)
}
torchfea_status torchfea_function_Sphere_set_y(const torchfea_handle_sphere *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Sphere>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Sphere_get_z(const torchfea_handle_sphere *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Sphere>(p_object)->m_z;)
}
torchfea_status torchfea_function_Sphere_set_z(const torchfea_handle_sphere *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Sphere>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Sphere_get_radius(const torchfea_handle_sphere *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Sphere>(p_object)->m_radius;)
}
torchfea_status torchfea_function_Sphere_set_radius(const torchfea_handle_sphere *p_object, double p_radius)
{
    TORCHFEA_CAD_CALL(object<torchfea::Sphere>(p_object)->m_radius = p_radius;)
}
torchfea_status torchfea_function_Cone_get_x(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_x;)
}
torchfea_status torchfea_function_Cone_set_x(const torchfea_handle_cone *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Cone_get_y(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_y;)
}
torchfea_status torchfea_function_Cone_set_y(const torchfea_handle_cone *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Cone_get_z(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_z;)
}
torchfea_status torchfea_function_Cone_set_z(const torchfea_handle_cone *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Cone_get_dx(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_dx;)
}
torchfea_status torchfea_function_Cone_set_dx(const torchfea_handle_cone *p_object, double p_dx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_dx = p_dx;)
}
torchfea_status torchfea_function_Cone_get_dy(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_dy;)
}
torchfea_status torchfea_function_Cone_set_dy(const torchfea_handle_cone *p_object, double p_dy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_dy = p_dy;)
}
torchfea_status torchfea_function_Cone_get_dz(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_dz;)
}
torchfea_status torchfea_function_Cone_set_dz(const torchfea_handle_cone *p_object, double p_dz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_dz = p_dz;)
}
torchfea_status torchfea_function_Cone_get_radius1(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_radius1;)
}
torchfea_status torchfea_function_Cone_set_radius1(const torchfea_handle_cone *p_object, double p_radius1)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_radius1 = p_radius1;)
}
torchfea_status torchfea_function_Cone_get_radius2(const torchfea_handle_cone *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Cone>(p_object)->m_radius2;)
}
torchfea_status torchfea_function_Cone_set_radius2(const torchfea_handle_cone *p_object, double p_radius2)
{
    TORCHFEA_CAD_CALL(object<torchfea::Cone>(p_object)->m_radius2 = p_radius2;)
}
torchfea_status torchfea_function_Torus_get_x(const torchfea_handle_torus *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Torus>(p_object)->m_x;)
}
torchfea_status torchfea_function_Torus_set_x(const torchfea_handle_torus *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Torus>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Torus_get_y(const torchfea_handle_torus *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Torus>(p_object)->m_y;)
}
torchfea_status torchfea_function_Torus_set_y(const torchfea_handle_torus *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Torus>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Torus_get_z(const torchfea_handle_torus *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Torus>(p_object)->m_z;)
}
torchfea_status torchfea_function_Torus_set_z(const torchfea_handle_torus *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Torus>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Torus_get_major_radius(const torchfea_handle_torus *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Torus>(p_object)->m_major_radius;)
}
torchfea_status torchfea_function_Torus_set_major_radius(const torchfea_handle_torus *p_object, double p_major_radius)
{
    TORCHFEA_CAD_CALL(object<torchfea::Torus>(p_object)->m_major_radius = p_major_radius;)
}
torchfea_status torchfea_function_Torus_get_minor_radius(const torchfea_handle_torus *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Torus>(p_object)->m_minor_radius;)
}
torchfea_status torchfea_function_Torus_set_minor_radius(const torchfea_handle_torus *p_object, double p_minor_radius)
{
    TORCHFEA_CAD_CALL(object<torchfea::Torus>(p_object)->m_minor_radius = p_minor_radius;)
}
torchfea_status torchfea_function_StepImport_get_filename(const torchfea_handle_step_import *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::StepImport>(p_object)->m_filename, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_StepImport_get_data(const torchfea_handle_step_import *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::StepImport>(p_object)->m_data, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_BooleanOperation_get_object_id(const torchfea_handle_boolean_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::BooleanOperation>(p_object)->m_object_id, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_BooleanOperation_get_tool_id(const torchfea_handle_boolean_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::BooleanOperation>(p_object)->m_tool_id, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_TransformOperation_get_input_id(const torchfea_handle_transform_operation *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::TransformOperation>(p_object)->m_input_id, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_Translate_get_dx(const torchfea_handle_translate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Translate>(p_object)->m_dx;)
}
torchfea_status torchfea_function_Translate_set_dx(const torchfea_handle_translate *p_object, double p_dx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Translate>(p_object)->m_dx = p_dx;)
}
torchfea_status torchfea_function_Translate_get_dy(const torchfea_handle_translate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Translate>(p_object)->m_dy;)
}
torchfea_status torchfea_function_Translate_set_dy(const torchfea_handle_translate *p_object, double p_dy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Translate>(p_object)->m_dy = p_dy;)
}
torchfea_status torchfea_function_Translate_get_dz(const torchfea_handle_translate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Translate>(p_object)->m_dz;)
}
torchfea_status torchfea_function_Translate_set_dz(const torchfea_handle_translate *p_object, double p_dz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Translate>(p_object)->m_dz = p_dz;)
}
torchfea_status torchfea_function_Rotate_get_x(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_x;)
}
torchfea_status torchfea_function_Rotate_set_x(const torchfea_handle_rotate *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Rotate_get_y(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_y;)
}
torchfea_status torchfea_function_Rotate_set_y(const torchfea_handle_rotate *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Rotate_get_z(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_z;)
}
torchfea_status torchfea_function_Rotate_set_z(const torchfea_handle_rotate *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Rotate_get_ax(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_ax;)
}
torchfea_status torchfea_function_Rotate_set_ax(const torchfea_handle_rotate *p_object, double p_ax)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_ax = p_ax;)
}
torchfea_status torchfea_function_Rotate_get_ay(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_ay;)
}
torchfea_status torchfea_function_Rotate_set_ay(const torchfea_handle_rotate *p_object, double p_ay)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_ay = p_ay;)
}
torchfea_status torchfea_function_Rotate_get_az(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_az;)
}
torchfea_status torchfea_function_Rotate_set_az(const torchfea_handle_rotate *p_object, double p_az)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_az = p_az;)
}
torchfea_status torchfea_function_Rotate_get_angle(const torchfea_handle_rotate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Rotate>(p_object)->m_angle;)
}
torchfea_status torchfea_function_Rotate_set_angle(const torchfea_handle_rotate *p_object, double p_angle)
{
    TORCHFEA_CAD_CALL(object<torchfea::Rotate>(p_object)->m_angle = p_angle;)
}
torchfea_status torchfea_function_Dilate_get_x(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_x;)
}
torchfea_status torchfea_function_Dilate_set_x(const torchfea_handle_dilate *p_object, double p_x)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_x = p_x;)
}
torchfea_status torchfea_function_Dilate_get_y(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_y;)
}
torchfea_status torchfea_function_Dilate_set_y(const torchfea_handle_dilate *p_object, double p_y)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_y = p_y;)
}
torchfea_status torchfea_function_Dilate_get_z(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_z;)
}
torchfea_status torchfea_function_Dilate_set_z(const torchfea_handle_dilate *p_object, double p_z)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_z = p_z;)
}
torchfea_status torchfea_function_Dilate_get_sx(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_sx;)
}
torchfea_status torchfea_function_Dilate_set_sx(const torchfea_handle_dilate *p_object, double p_sx)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_sx = p_sx;)
}
torchfea_status torchfea_function_Dilate_get_sy(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_sy;)
}
torchfea_status torchfea_function_Dilate_set_sy(const torchfea_handle_dilate *p_object, double p_sy)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_sy = p_sy;)
}
torchfea_status torchfea_function_Dilate_get_sz(const torchfea_handle_dilate *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Dilate>(p_object)->m_sz;)
}
torchfea_status torchfea_function_Dilate_set_sz(const torchfea_handle_dilate *p_object, double p_sz)
{
    TORCHFEA_CAD_CALL(object<torchfea::Dilate>(p_object)->m_sz = p_sz;)
}
torchfea_status torchfea_function_Mirror_get_a(const torchfea_handle_mirror *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Mirror>(p_object)->m_a;)
}
torchfea_status torchfea_function_Mirror_set_a(const torchfea_handle_mirror *p_object, double p_a)
{
    TORCHFEA_CAD_CALL(object<torchfea::Mirror>(p_object)->m_a = p_a;)
}
torchfea_status torchfea_function_Mirror_get_b(const torchfea_handle_mirror *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Mirror>(p_object)->m_b;)
}
torchfea_status torchfea_function_Mirror_set_b(const torchfea_handle_mirror *p_object, double p_b)
{
    TORCHFEA_CAD_CALL(object<torchfea::Mirror>(p_object)->m_b = p_b;)
}
torchfea_status torchfea_function_Mirror_get_c(const torchfea_handle_mirror *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Mirror>(p_object)->m_c;)
}
torchfea_status torchfea_function_Mirror_set_c(const torchfea_handle_mirror *p_object, double p_c)
{
    TORCHFEA_CAD_CALL(object<torchfea::Mirror>(p_object)->m_c = p_c;)
}
torchfea_status torchfea_function_Mirror_get_d(const torchfea_handle_mirror *p_object, double *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::Mirror>(p_object)->m_d;)
}
torchfea_status torchfea_function_Mirror_set_d(const torchfea_handle_mirror *p_object, double p_d)
{
    TORCHFEA_CAD_CALL(object<torchfea::Mirror>(p_object)->m_d = p_d;)
}
torchfea_status torchfea_function_CADSetDefinition_get_name(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::CADSetDefinition>(p_object)->m_name, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_CADSetDefinition_get_kind(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::CADSetDefinition>(p_object)->m_kind, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_CADSetDefinition_get_selector(const torchfea_handle_cad_set_definition *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(object<torchfea::CADSetDefinition>(p_object)->m_selector, p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_CADHistory_add_box(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, torchfea_handle_box **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_box{object<torchfea::CADHistory>(p_object)->add_box(p_x, p_y, p_z, p_dx, p_dy, p_dz)};)
}
torchfea_status torchfea_function_CADHistory_add_wedge(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_ltx, torchfea_handle_wedge **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_wedge{object<torchfea::CADHistory>(p_object)->add_wedge(p_x, p_y, p_z, p_dx, p_dy, p_dz, p_ltx)};)
}
torchfea_status torchfea_function_CADHistory_add_cylinder(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius, torchfea_handle_cylinder **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cylinder{object<torchfea::CADHistory>(p_object)->add_cylinder(p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius)};)
}
torchfea_status torchfea_function_CADHistory_add_sphere(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_radius, torchfea_handle_sphere **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_sphere{object<torchfea::CADHistory>(p_object)->add_sphere(p_x, p_y, p_z, p_radius)};)
}
torchfea_status torchfea_function_CADHistory_add_cone(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_dx, double p_dy, double p_dz, double p_radius1, double p_radius2, torchfea_handle_cone **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cone{object<torchfea::CADHistory>(p_object)->add_cone(p_x, p_y, p_z, p_dx, p_dy, p_dz, p_radius1, p_radius2)};)
}
torchfea_status torchfea_function_CADHistory_add_torus(const torchfea_handle_cad_history *p_object, double p_x, double p_y, double p_z, double p_major_radius, double p_minor_radius, torchfea_handle_torus **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_torus{object<torchfea::CADHistory>(p_object)->add_torus(p_x, p_y, p_z, p_major_radius, p_minor_radius)};)
}
torchfea_status torchfea_function_CADHistory_fuse(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_fuse **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_fuse{object<torchfea::CADHistory>(p_object)->fuse(required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_function_CADHistory_cut(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_cut **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cut{object<torchfea::CADHistory>(p_object)->cut(required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_function_CADHistory_intersect(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_intersect **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_intersect{object<torchfea::CADHistory>(p_object)->intersect(required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_function_CADHistory_fragment(const torchfea_handle_cad_history *p_object, const char *p_object_id, const char *p_tool_id, torchfea_handle_fragment **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_fragment{object<torchfea::CADHistory>(p_object)->fragment(required(p_object_id), required(p_tool_id))};)
}
torchfea_status torchfea_function_CADHistory_translate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_dx, double p_dy, double p_dz, torchfea_handle_translate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_translate{object<torchfea::CADHistory>(p_object)->translate(required(p_input_id), p_dx, p_dy, p_dz)};)
}
torchfea_status torchfea_function_CADHistory_rotate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_x, double p_y, double p_z, double p_ax, double p_ay, double p_az, double p_angle, torchfea_handle_rotate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_rotate{object<torchfea::CADHistory>(p_object)->rotate(required(p_input_id), p_x, p_y, p_z, p_ax, p_ay, p_az, p_angle)};)
}
torchfea_status torchfea_function_CADHistory_dilate(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_x, double p_y, double p_z, double p_sx, double p_sy, double p_sz, torchfea_handle_dilate **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_dilate{object<torchfea::CADHistory>(p_object)->dilate(required(p_input_id), p_x, p_y, p_z, p_sx, p_sy, p_sz)};)
}
torchfea_status torchfea_function_CADHistory_mirror(const torchfea_handle_cad_history *p_object, const char *p_input_id, double p_a, double p_b, double p_c, double p_d, torchfea_handle_mirror **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_mirror{object<torchfea::CADHistory>(p_object)->mirror(required(p_input_id), p_a, p_b, p_c, p_d)};)
}
torchfea_status torchfea_function_CADHistory_import_step(const torchfea_handle_cad_history *p_object, const char *p_path, torchfea_handle_step_import **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_step_import{object<torchfea::CADHistory>(p_object)->import_step(std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))))};)
}
torchfea_status torchfea_function_CADHistory_export_step(const torchfea_handle_cad_history *p_object, const char *p_path)
{
    TORCHFEA_CAD_CALL(torchfea::export_step(*object<torchfea::CADHistory>(p_object), std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))));)
}
torchfea_status torchfea_function_CADHistory_mesh(const torchfea_handle_cad_history *p_object, double p_mesh_size, torchfea_handle_part **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_part{object<torchfea::CADHistory>(p_object)->mesh(p_mesh_size)};)
}
torchfea_status torchfea_function_CADHistory_add(const torchfea_handle_cad_history *p_object, const torchfea_handle_cad_operation *p_operation, torchfea_handle_cad_operation **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_operation{object<torchfea::CADHistory>(p_object)->add(object<torchfea::CADOperation>(p_operation))};)
}
torchfea_status torchfea_function_CADHistory_set_set(const torchfea_handle_cad_history *p_object, const char *p_name, const char *p_kind, const char *p_selector, torchfea_handle_cad_set_definition **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_set_definition{std::make_shared<torchfea::CADSetDefinition>(object<torchfea::CADHistory>(p_object)->set_set(required(p_name),required(p_kind),required(p_selector)))};)
}
torchfea_status torchfea_function_CADHistory_remove_set(const torchfea_handle_cad_history *p_object, const char *p_name, const char *p_kind)
{
    TORCHFEA_CAD_CALL(object<torchfea::CADHistory>(p_object)->remove_set(required(p_name), required(p_kind));)
}
torchfea_status torchfea_function_CADHistory_operation_at(const torchfea_handle_cad_history *p_object, size_t p_index, torchfea_handle_cad_operation **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_operation{object<torchfea::CADHistory>(p_object)->m_operations.at(p_index)};)
}
torchfea_status torchfea_function_CADHistory_get_operation_count(const torchfea_handle_cad_history *p_object, size_t *p_out_value)
{
    reset(p_out_value);
    TORCHFEA_CAD_CALL(required(p_out_value);
        *p_out_value = object<torchfea::CADHistory>(p_object)->m_operations.size();)
}
torchfea_status torchfea_function_CADHistory_preview_json(const torchfea_handle_cad_history *p_object, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    TORCHFEA_CAD_CALL(copy_string(torchfea::preview_json(*object<torchfea::CADHistory>(p_object)), p_buffer,p_capacity,p_required);)
}
torchfea_status torchfea_function_CADModel_add_part(const torchfea_handle_cad_model *p_object, const char *p_name, torchfea_handle_cad_history **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_history{object<torchfea::CADModel>(p_object)->add_part(required(p_name))};)
}
torchfea_status torchfea_function_CADModel_get_part(const torchfea_handle_cad_model *p_object, const char *p_name, torchfea_handle_cad_history **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_history{object<torchfea::CADModel>(p_object)->get_part(required(p_name))};)
}
torchfea_status torchfea_function_CADModel_delete_part(const torchfea_handle_cad_model *p_object, const char *p_name)
{
    TORCHFEA_CAD_CALL(object<torchfea::CADModel>(p_object)->delete_part(required(p_name));)
}
torchfea_status torchfea_function_CADModel_set_part(const torchfea_handle_cad_model *p_object, const char *p_name, const torchfea_handle_cad_history *p_history, torchfea_handle_cad_history **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_history{object<torchfea::CADModel>(p_object)->set_part(required(p_name), object<torchfea::CADHistory>(p_history))};)
}
torchfea_status torchfea_function_CADModel_mesh_part(const torchfea_handle_cad_model *p_object, const char *p_name, double p_mesh_size, torchfea_handle_part **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_part{object<torchfea::CADModel>(p_object)->mesh_part(required(p_name), p_mesh_size)};)
}
torchfea_status torchfea_function_FEAController_get_cad(const torchfea_handle_fea_controller *p_object, torchfea_handle_cad_model **p_out_object)
{
    reset(p_out_object);
    TORCHFEA_CAD_CALL(required(p_out_object);
        *p_out_object = new torchfea_handle_cad_model{object<torchfea::FEAController>(p_object)->m_cad};)
}

#undef TORCHFEA_CAD_CALL
