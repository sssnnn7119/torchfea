#include <torchfea.h>
#include <math.h>
#include <stdio.h>

/// Checks header compatibility, owned result lifetime and an equilibrium pressure adjoint.
/// @param[in] p_argc Number of arguments, including the executable.
/// @param[in] p_argv Fixture path in argument one.
/// @return Zero when the ABI contract holds.
int main(int p_argc, char **p_argv)
{
    torchfea_model *model = NULL;
    torchfea_result *result = NULL;
    torchfea_mesh_view mesh = {0};
    torchfea_result_info info = {0};
    double displacement[12] = {0};
    double seed[12] = {0};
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
        torchfea_solve(model, NULL, 0, 1e-12, true, NULL, &result) != TORCHFEA_OK)
    {
        goto finish;
    }
    torchfea_free_model(model);
    model = NULL;
    seed[11] = 1.0;
    if (torchfea_get_result_info(result, &info) == TORCHFEA_OK && info.m_node_count == 4 &&
        info.m_max_residual < 1e-12 &&
        torchfea_displacement(result, displacement, 11) == TORCHFEA_INVALID_ARGUMENT &&
        torchfea_displacement(result, displacement, 12) == TORCHFEA_OK && displacement[11] < 0 &&
        torchfea_pressure_vjp(result, seed, 12, &gradient, 1) == TORCHFEA_OK && isfinite(gradient) &&
        gradient < 0)
    {
        status = 0;
    }
finish:
    if (status)
    {
        fprintf(stderr, "Native ABI test failed: %s\n", torchfea_error());
    }
    torchfea_free_result(result);
    torchfea_free_model(model);
    return status;
}
