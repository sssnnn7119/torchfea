#include "torchfea.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

/// Assigns the differentiable [node, xyz] design Tensor to final_model.
///
/// @param[in] p_assembly Assembly containing the final_model part.
/// @param[in] p_design_vars Reference node coordinates [node, 3].
/// @param[in,out] p_user_data Unused callback context.
/// @return Status of storing the live coordinate Tensor.
static torchfea_status apply_node_coordinates(torchfea_handle_assembly *p_assembly,
                                              const torchfea_handle_tensor *p_design_vars,
                                              void *p_user_data)
{
    torchfea_handle_part *part = NULL;
    (void)p_user_data;
    torchfea_function_Assembly_get_part(p_assembly, "final_model", &part);
    const torchfea_status status = torchfea_function_Part_set_nodes(part, p_design_vars);
    torchfea_destroy_part(part);
    return status;
}

/// Returns GC[-2], the head reference point's y rotation in this single-part model.
///
/// @param[in] p_results Single equilibrium result supplied by the sensitivity solver.
/// @param[in] p_result_count Unused result count; this example uses one state.
/// @param[in] p_assembly Unused assembly argument.
/// @param[in,out] p_user_data Unused callback context.
/// @param[out] p_out_objective Owned scalar rotation Tensor transferred to the solver.
/// @return Status of selecting the rotation while retaining its displacement graph.
static torchfea_status reference_rotation(torchfea_handle_static_result *const *p_results,
                                          size_t p_result_count,
                                          torchfea_handle_assembly *p_assembly,
                                          void *p_user_data,
                                          torchfea_handle_tensor **p_out_objective)
{
    torchfea_handle_tensor *gc = NULL;
    (void)p_result_count;
    (void)p_assembly;
    (void)p_user_data;
    torchfea_function_StaticResult_get_gc(p_results[0], &gc);
    const torchfea_status status = torchfea_function_Tensor_select(gc, 0, -2, p_out_objective);
    torchfea_destroy_tensor(gc);
    return status;
}

int main(int p_argc, char **p_argv)
{
    const char *input = p_argc > 1 ? p_argv[1] : "example/models/C3D4.inp";
    const char *sensitivity_path = p_argc > 3 ? p_argv[3] : "build/pressure_sensitivity.csv";
    if (p_argc <= 3)
    {
#ifdef _WIN32
        (void)_mkdir("build");
#else
        (void)mkdir("build", 0777);
#endif
    }
    const char *device = p_argc > 4 ? p_argv[4] : "cpu";
    const int64_t fixed_dofs[] = {0, 1, 2};
    const double zero_position[] = {0., 0., 0.};
    const double reference_position[] = {0., 0., 80.};
    const int64_t reference_shape[] = {3};
    torchfea_handle_fea_inp *deck = NULL;
    torchfea_handle_fea_controller *controller = NULL;
    torchfea_handle_assembly *assembly = NULL;
    torchfea_handle_instance *instance = NULL;
    torchfea_handle_static_implicit_solver *solver = NULL;
    torchfea_handle_pressure *pressure = NULL;
    torchfea_handle_boundary_condition *boundary = NULL;
    torchfea_handle_reference_point *reference_point = NULL;
    torchfea_handle_couple *couple = NULL;
    torchfea_handle_part *part = NULL;
    torchfea_handle_static_result *result = NULL;
    torchfea_handle_tensor *reference_node = NULL;
    torchfea_handle_tensor *zero_placement = NULL;
    torchfea_handle_tensor *design_vars = NULL;
    torchfea_handle_tensor *gradient = NULL;
    torchfea_handle_tensor *rotation = NULL;
    torchfea_options_static options;
    int converged = 0;

    torchfea_function_Runtime_set_default_dtype(TORCHFEA_FLOAT64);
    torchfea_create_fea_inp(&deck);
    torchfea_function_FeaInp_read_inp(deck, input);
    torchfea_function_FeaInp_to_controller(deck, 0, &controller);
    torchfea_function_FEAController_get_assembly(controller, &assembly);
    torchfea_create_tensor(
        zero_position, sizeof(zero_position), reference_shape, 1, TORCHFEA_FLOAT64, NULL, 0, &zero_placement);
    torchfea_create_instance("final_model", zero_placement, zero_placement, &instance);
    torchfea_function_Assembly_add_instance(assembly, instance, "final_model");
    torchfea_options_static_default(&options);
    options.m_tol_error = 1e-8;
    torchfea_create_static_implicit_solver(&options, &solver);
    torchfea_function_FEAController_set_solver(controller, solver);
    torchfea_create_pressure("final_model", "surface_1_All", .06, &pressure);
    torchfea_function_Assembly_add_load(assembly, pressure, "pressure-1");
    torchfea_create_boundary_condition("final_model", "surface_0_Bottom", fixed_dofs, 3, &boundary);
    torchfea_function_Assembly_add_boundary(assembly, boundary, "fixed-bottom");
    torchfea_create_tensor(reference_position,
                           sizeof(reference_position),
                           reference_shape,
                           1,
                           TORCHFEA_FLOAT64,
                           NULL,
                           0,
                           &reference_node);
    torchfea_create_reference_point(reference_node, &reference_point);
    torchfea_function_Assembly_add_reference_point(assembly, reference_point, "head-rp");
    torchfea_create_couple("final_model", "surface_0_Head", "head-rp", &couple);
    torchfea_function_Assembly_add_constraint(assembly, couple, "head-couple");

    torchfea_function_FEAController_initialize(controller);
    torchfea_function_FEAController_change_device(controller, device);
    torchfea_function_FEAController_solve(controller, NULL, 0, 0, &result);
    torchfea_function_StaticResult_get_converged(result, &converged);
    printf("Converged: %s\n", converged ? "yes" : "no");
    if (!converged)
    {
        return EXIT_FAILURE;
    }
    if (p_argc > 2)
    {
        torchfea_function_StaticResult_save(result, p_argv[2]);
    }
    reference_rotation(&result, 1, assembly, NULL, &rotation);
    double rotation_y = 0.;
    torchfea_function_Tensor_copy_data(rotation, &rotation_y, sizeof(rotation_y));
    printf("Head reference-point rotation about y: %.12g rad\n", rotation_y);

    // As in the Python example: design = part.nodes, objective = result.GC[-2].
    torchfea_function_Assembly_get_part(assembly, "final_model", &part);
    torchfea_function_Part_get_nodes(part, &design_vars);
    const torchfea_status status = torchfea_function_StaticImplicitSolver_get_sensitivity(
        solver, result, design_vars, apply_node_coordinates, reference_rotation, NULL, &gradient);
    if (status != TORCHFEA_OK)
    {
        fprintf(stderr, "%s\n", torchfea_function_Runtime_get_last_error());
        return EXIT_FAILURE;
    }

    // The gradient has the same [node, xyz] shape as the part coordinates.
    int64_t shape[2];
    torchfea_function_Tensor_copy_shape(gradient, shape, 2);
    const size_t bytes = (size_t)shape[0] * 3 * sizeof(double);
    double (*coordinates)[3] = malloc(bytes);
    double (*derivatives)[3] = malloc(bytes);
    torchfea_function_Tensor_copy_data(design_vars, coordinates, bytes);
    torchfea_function_Tensor_copy_data(gradient, derivatives, bytes);
    FILE *csv = fopen(sensitivity_path, "w");
    if (!csv)
    {
        perror(sensitivity_path);
        return EXIT_FAILURE;
    }
    fprintf(csv, "part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz\n");
    for (int64_t node_index = 0; node_index < shape[0]; ++node_index)
    {
        fprintf(csv,
                "final_model,%lld,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                (long long)node_index,
                coordinates[node_index][0],
                coordinates[node_index][1],
                coordinates[node_index][2],
                derivatives[node_index][0],
                derivatives[node_index][1],
                derivatives[node_index][2]);
    }
    fclose(csv);
    printf("Saved sensitivities for %lld nodes to %s\n", (long long)shape[0], sensitivity_path);

    free(derivatives);
    free(coordinates);
    torchfea_destroy_tensor(rotation);
    torchfea_destroy_tensor(gradient);
    torchfea_destroy_tensor(design_vars);
    torchfea_destroy_tensor(reference_node);
    torchfea_destroy_tensor(zero_placement);
    torchfea_destroy_static_result(result);
    torchfea_destroy_part(part);
    torchfea_destroy_couple(couple);
    torchfea_destroy_reference_point(reference_point);
    torchfea_destroy_boundary_condition(boundary);
    torchfea_destroy_pressure(pressure);
    torchfea_destroy_static_implicit_solver(solver);
    torchfea_destroy_instance(instance);
    torchfea_destroy_assembly(assembly);
    torchfea_destroy_fea_controller(controller);
    torchfea_destroy_fea_inp(deck);
    return EXIT_SUCCESS;
}
