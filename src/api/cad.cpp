#include "common.h"

using namespace torchfea::detail;

#ifdef TORCHFEA_ENABLE_CAD
#include "cad/boundary.h"
#include "cad/gmsh.h"
#include "cad/history.h"

struct torchfea_handle_cad_history
{
    torchfea::cad::CADHistory m_value;
};
struct torchfea_handle_cad_boundary
{
    torchfea::cad::CADBoundary m_value;
    std::string m_name;
};
struct torchfea_handle_mesh_data
{
    torchfea::cad::MeshData m_value;
};

#else
namespace
{
    /// Preserve the C ABI and clear all outputs when CAD is disabled.
    /// @param[out] p_outputs Output slots supplied by the caller.
    /// @return Module availability error.
    template <class... T> torchfea_status cad_disabled(T *...p_outputs)
    {
        const auto clear = [](auto *p_out)
        {
            if (p_out)
            {
                *p_out = {};
            }
        };
        (clear(p_outputs), ...);
        return fail(TORCHFEA_RUNTIME_ERROR, "CAD support requires TORCHFEA_ENABLE_CAD=ON.");
    }
}
#endif

extern "C"
{
torchfea_status torchfea_function_GmshSession_set_library(const char *p_path)
{
#ifdef TORCHFEA_ENABLE_CAD
    return invoke_api([&] { torchfea::cad::GmshSession::set_library(path(p_path)); });
#else
    return cad_disabled();
#endif
}

torchfea_status torchfea_create_CADHistory(const char *p_document, torchfea_handle_cad_history **p_out_history)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_history, [&]
                  { return new torchfea_handle_cad_history{torchfea::cad::CADHistory::from_json(name(p_document))}; });
#else
    return cad_disabled(p_out_history);
#endif
}

torchfea_status torchfea_function_CADHistory_load(const char *p_path, torchfea_handle_cad_history **p_out_history)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_history,
                  [&] { return new torchfea_handle_cad_history{torchfea::cad::CADHistory::load(path(p_path))}; });
#else
    return cad_disabled(p_out_history);
#endif
}

torchfea_status torchfea_function_CADHistory_save(const torchfea_handle_cad_history *p_history, const char *p_path)
{
#ifdef TORCHFEA_ENABLE_CAD
    return invoke_api([&] { required(p_history).m_value.save(path(p_path)); });
#else
    return cad_disabled();
#endif
}

torchfea_status torchfea_function_CADHistory_export_step(const torchfea_handle_cad_history *p_history,
                                                         const char *p_path)
{
#ifdef TORCHFEA_ENABLE_CAD
    return invoke_api([&] { required(p_history).m_value.export_step(path(p_path)); });
#else
    return cad_disabled();
#endif
}

torchfea_status torchfea_function_CADHistory_preview(const torchfea_handle_cad_history *p_history,
                                                     torchfea_handle_tensor **p_out_nodes,
                                                     torchfea_handle_tensor **p_out_triangles,
                                                     torchfea_handle_tensor **p_out_tags)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output_tensors<3>({p_out_nodes, p_out_triangles, p_out_tags},
                             [&]
                             {
                                 const auto mesh = required(p_history).m_value.preview();
                                 return std::array{mesh.m_nodes, mesh.m_triangles, mesh.m_surface_tags};
                             });
#else
    return cad_disabled(p_out_nodes, p_out_triangles, p_out_tags);
#endif
}

torchfea_status torchfea_function_CADHistory_mesh_data(const torchfea_handle_cad_history *p_history,
                                                       torchfea_handle_mesh_data **p_out_mesh)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_mesh, [&] { return new torchfea_handle_mesh_data{required(p_history).m_value.mesh_data()}; });
#else
    return cad_disabled(p_out_mesh);
#endif
}

void torchfea_destroy_CADHistory(torchfea_handle_cad_history *p_handle)
{
#ifdef TORCHFEA_ENABLE_CAD
    delete p_handle;
#endif
}

torchfea_status torchfea_create_CADBoundary(torchfea_handle_cad_boundary **p_out_boundary)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_boundary, [] { return new torchfea_handle_cad_boundary{}; });
#else
    return cad_disabled(p_out_boundary);
#endif
}

torchfea_status torchfea_function_CADBoundary_set_exterior(torchfea_handle_cad_boundary *p_boundary,
                                                           const torchfea_handle_tensor *p_nodes,
                                                           const torchfea_handle_tensor *p_triangles,
                                                           const char *p_name)
{
#ifdef TORCHFEA_ENABLE_CAD
    return invoke_api(
        [&]
        {
            required(p_boundary).m_value.set_exterior({tensor(p_nodes), tensor(p_triangles), {}}, p_name ? p_name : "");
        });
#else
    return cad_disabled();
#endif
}

torchfea_status torchfea_function_CADBoundary_add_cavity(torchfea_handle_cad_boundary *p_boundary,
                                                         const torchfea_handle_tensor *p_nodes,
                                                         const torchfea_handle_tensor *p_triangles, const char *p_name,
                                                         const char **p_out_name)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_name,
                  [&]
                  {
                      auto &boundary = required(p_boundary);
                      boundary.m_name =
                          boundary.m_value.add_cavity({tensor(p_nodes), tensor(p_triangles), {}}, p_name ? p_name : "");
                      return boundary.m_name.c_str();
                  });
#else
    return cad_disabled(p_out_name);
#endif
}

torchfea_status torchfea_function_CADBoundary_mesh_data(const torchfea_handle_cad_boundary *p_boundary,
                                                        const double p_mesh_size,
                                                        torchfea_handle_mesh_data **p_out_mesh)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_mesh,
                  [&] { return new torchfea_handle_mesh_data{required(p_boundary).m_value.mesh_data(p_mesh_size)}; });
#else
    return cad_disabled(p_out_mesh);
#endif
}

void torchfea_destroy_CADBoundary(torchfea_handle_cad_boundary *p_handle)
{
#ifdef TORCHFEA_ENABLE_CAD
    delete p_handle;
#endif
}

torchfea_status torchfea_function_MeshData_to_part(const torchfea_handle_mesh_data *p_mesh, const uint8_t p_order,
                                                   torchfea_handle_part_definition **p_out_part)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_part,
                  [&] { return new torchfea_handle_part_definition{required(p_mesh).m_value.to_part(p_order)}; });
#else
    return cad_disabled(p_out_part);
#endif
}

torchfea_status torchfea_function_MeshData_get_element_set_count(const torchfea_handle_mesh_data *p_mesh,
                                                                 size_t *p_out_count)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_count, [&] { return required(p_mesh).m_value.m_element_sets.size(); });
#else
    return cad_disabled(p_out_count);
#endif
}

torchfea_status torchfea_function_MeshData_get_element_set_name(const torchfea_handle_mesh_data *p_mesh,
                                                                const size_t p_index, const char **p_out_name)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(p_out_name, [&] { return entry_name(required(p_mesh).m_value.m_element_sets, p_index); });
#else
    return cad_disabled(p_out_name);
#endif
}

torchfea_status torchfea_function_MeshData_get_element_set(const torchfea_handle_mesh_data *p_mesh, const char *p_name,
                                                           torchfea_handle_tensor **p_out_rows)
{
#ifdef TORCHFEA_ENABLE_CAD
    return output(
        p_out_rows,
        [&] { return owned(torch::tensor(required(p_mesh).m_value.m_element_sets.at(name(p_name)), torch::kLong)); });
#else
    return cad_disabled(p_out_rows);
#endif
}

void torchfea_destroy_MeshData(torchfea_handle_mesh_data *p_handle)
{
#ifdef TORCHFEA_ENABLE_CAD
    delete p_handle;
#endif
}
}
