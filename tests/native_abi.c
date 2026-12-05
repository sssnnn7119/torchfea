#include <torchfea.h>
#include <math.h>
#include <stdio.h>

/// Seeds the objective J = GC[-1], with zero direct dependence on the design.
///
/// @param[in] context Caller-owned data passed through to the callbacks.
/// @param[in] gc Independent generalized coordinates.
/// @param[in] n N.
/// @param[in] design Tensor of design variables to differentiate.
/// @param[in] count Number of entries in the supplied buffer.
/// @return Objective.
static bool objective(void *context, double *gc, size_t n, double *design, size_t count)
{
    (void)context;
    if (n != 3 || count != 1) return false;
    gc[0] = gc[1] = design[0] = 0.;
    gc[2] = 1.;
    return true;
}

/// Differentiates W.T R through the graph retained by the native assembly.
///
/// @param[in] context Caller-owned data passed through to the callbacks.
/// @param[in] w W.
/// @param[in] n N.
/// @param[in] design Tensor of design variables to differentiate.
/// @param[in] count Number of entries in the supplied buffer.
/// @return W.T R through the graph retained by the native assembly.
static bool work(void *context, const double *w, size_t n, double *design, size_t count)
{
    return count == 1 && torchfea_backward(context, (torchfea_array){w,n}, NULL, NULL, design) == TORCHFEA_OK;
}

/// Checks header compatibility, owned result lifetime and an equilibrium pressure adjoint.
/// @param[in] p_argc Number of arguments, including the executable.
/// @param[in] p_argv Fixture path in argument one.
/// @return Zero on success, or a nonzero exit code on failure.
int main(int p_argc, char **p_argv)
{
    torchfea_model *model = NULL;
    torchfea_result *result = NULL;
    torchfea_mesh_view mesh = {0};
    torchfea_result_info info = {0};
    double displacement[12] = {0};
    double gc[3], residual[3], load = 0.06;
    size_t size = 0;
    torchfea_graph *graph = NULL;
    double gradient = 0;
    int status = 1;
    if (p_argc != 2 || torchfea_abi_version() != TORCHFEA_ABI_VERSION)
    {
        return 1;
    }
    if (torchfea_read_inp(p_argv[1], &model) != TORCHFEA_OK ||
        torchfea_mesh(model, "Loaded", &mesh) != TORCHFEA_OK || mesh.m_node_count != 4 ||
        mesh.m_face_count != 1 || torchfea_fix_nodes(model, "Tet", "Fixed") != TORCHFEA_OK ||
        torchfea_add_pressure(model, "Tet", "Loaded", 0.06, "pressure-1") != TORCHFEA_OK ||
        torchfea_add_pressure(model, "Tet", "Loaded", 0.06, "pressure-1") !=
            TORCHFEA_INVALID_ARGUMENT ||
        torchfea_solve(model, NULL, 0, 1e-12, NULL, &result) != TORCHFEA_OK)
    {
        goto finish;
    }
    if (torchfea_coordinates(result, gc, 3, &size) != TORCHFEA_OK || size != 3 ||
        torchfea_assembly_field(model, TORCHFEA_FORCE, (torchfea_array){gc,3},
                               (torchfea_array){mesh.m_nodes,12}, (torchfea_array){&load,1},
                               residual, 3, &graph) != TORCHFEA_OK ||
        torchfea_get_sensitivity(model, (torchfea_array){gc,3}, objective, work, graph, &gradient, 1) != TORCHFEA_OK)
        goto finish;
    torchfea_free_model(model);
    model = NULL;
    if (torchfea_get_result_info(result, &info) == TORCHFEA_OK && info.m_node_count == 4 &&
        info.m_max_residual < 1e-12 &&
        torchfea_displacement(result, displacement, 11) == TORCHFEA_INVALID_ARGUMENT &&
        torchfea_displacement(result, displacement, 12) == TORCHFEA_OK && displacement[11] < 0 &&
        isfinite(gradient) &&
        gradient < 0)
    {
        status = 0;
    }
finish:
    if (status)
    {
        fprintf(stderr, "Native ABI test failed: %s\n", torchfea_error());
    }
    torchfea_free_graph(graph);
    torchfea_free_result(result);
    torchfea_free_model(model);
    return status;
}
