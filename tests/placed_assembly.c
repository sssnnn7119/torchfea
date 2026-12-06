#include <torchfea.h>
#include <math.h>
#include <stdio.h>

/// Creates two solid blocks sharing local names, solves one load case, and replays a native archive.
///
/// @param[in] p_argc Number of command-line arguments.
/// @param[in] p_argv Command-line arguments, including the executable name.
/// @return Zero on success, or a nonzero exit code on failure.
int main(int p_argc, char **p_argv)
{
    if (p_argc != 2)
        return 1;
    const double left[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double right[] = {2, 0, 0, 3, 0, 0, 2, 1, 0, 2, 0, 1};
    const torchfea_instance_mesh instances[] = {{"left", {left, 12}}, {"right", {right, 12}}};
    const int32_t cell[] = {0, 1, 2, 3}, fixed[] = {0, 1, 2};
    const torchfea_mesh_table tables[] = {{0, "solid", "C3D4", cell, 4},
                                          {0, "base", NULL, fixed, 3},
                                          {1, "solid", "C3D4", cell, 4},
                                          {1, "base", NULL, fixed, 3}};
    const double young = 1000., poisson = .3, density[] = {0, 0, 1};
    const torchfea_material_parameter parameters[] = {{{&young, 1}, 0, {0, 0}}, {{&poisson, 1}, 0, {0, 0}}};
    torchfea_model *model = NULL, *restored = NULL;
    torchfea_result *solution = NULL;
    int status = 1;
    if (torchfea_assembly_create(instances, 2, tables, 4, &model))
        goto finish;
    for (size_t i = 0; i < 2; ++i)
    {
        const char *name = instances[i].m_name;
        if (torchfea_assembly_set_block_material(model, name, "solid", "elastic", "LinearElastic", NULL, 0,
                                        parameters, 2) ||
            torchfea_assembly_fix_nodes(model, name, "base"))
            goto finish;
    }
    if (torchfea_assembly_add_vector_load(model, 1, "right", "solid", -1, density, "body") ||
        torchfea_model_save_with_options(model, p_argv[1], false) || torchfea_model_load(p_argv[1], &restored) ||
        torchfea_static_solver_solve(restored, NULL, 0, 1e-12, NULL, &solution))
        goto finish;
    double displacement[24];
    if (torchfea_result_displacement(solution, displacement, 24))
        goto finish;
    if (fabs(displacement[11]) < 1e-13 && displacement[23] > 0)
        status = 0;
finish:
    if (status)
        fprintf(stderr, "Placed assembly failed: %s\n", torchfea_library_error());
    torchfea_result_free(solution);
    torchfea_model_free(restored);
    torchfea_model_free(model);
    return status;
}
