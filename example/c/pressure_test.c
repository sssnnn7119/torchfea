#include "model.h"
#include "output.h"

#include <stdio.h>
#include <stdlib.h>

/// Connects the design coordinates to the part in the sensitivity model.
/// @param[in,out] p_definition Temporary definition for the current design graph.
/// @param[in] p_nodes Original nodal coordinates.
/// @param[in] p_context Unused.
/// @return Status of the part lookup or update.
static torchfea_status set_nodes(torchfea_handle_assembly_definition *p_definition,
                                 const torchfea_handle_tensor *p_nodes, void *p_context)
{
    (void)p_context;
    return torchfea_function_AssemblyDefinition_set_part_parameters(p_definition, "final_model", p_nodes);
}

/// Reads RP1's rotation about Y from a full displacement field.
/// @param[in] p_assembly Numbered model.
/// @param[in] p_rgc Full displacement tensor.
/// @param[out] p_rotation Scalar rotation in radians.
/// @return Status of the coordinate lookup or selection.
static torchfea_status reference_rotation(const torchfea_handle_assembly *p_assembly,
                                          const torchfea_handle_tensor *p_rgc, torchfea_handle_tensor **p_rotation)
{
    int64_t begin, end;
    const torchfea_status status = torchfea_function_Assembly_get_rgc_slice(p_assembly, "RP1", &begin, &end);
    return status == TORCHFEA_OK ? torchfea_function_Tensor_select(p_rgc, 0, begin + 4, p_rotation) : status;
}

/// Evaluates the reference-point rotation on the sensitivity graph.
/// @param[in] p_states State for the requested step.
/// @param[in] p_count Number of requested steps, one in this example.
/// @param[in] p_context Unused.
/// @param[out] p_rotation Differentiable rotation in radians.
/// @return Status of the first failed operation, or TORCHFEA_OK.
static torchfea_status objective(const torchfea_handle_static_sensitivity_state *const *p_states, size_t p_count,
                                 void *p_context, torchfea_handle_tensor **p_rotation)
{
    (void)p_count;
    (void)p_context;
    const torchfea_handle_assembly *assembly;
    torchfea_handle_tensor *gc = NULL, *rgc = NULL;
    torchfea_status status = torchfea_function_StaticSensitivityState_get_assembly(p_states[0], &assembly);
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_StaticSensitivityState_get_gc(p_states[0], &gc);
    }
    if (status == TORCHFEA_OK)
    {
        status = torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc);
    }
    if (status == TORCHFEA_OK)
    {
        status = reference_rotation(assembly, rgc, p_rotation);
    }
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    return status;
}

/// Registers one absolute pressure target.
/// @param[in,out] p_solver Solver receiving the step.
/// @param[in] p_step New step name.
/// @param[in] p_pressure Target pressure.
/// @param[in] p_parent Parent step, or NULL for a root.
static void add_pressure_step(torchfea_handle_static_implicit_solver *p_solver, const char *p_step, double p_pressure,
                              const char *p_parent)
{
    torchfea_handle_tensor *value = scalar(p_pressure);
    torchfea_handle_load_parameters *parameters;
    torchfea_handle_work_condition *step;
    run(torchfea_create_PressureParameters(value, &parameters));
    run(torchfea_create_WorkCondition(p_step, &step));
    run(torchfea_function_WorkCondition_set_load_parameters(step, "pressure", parameters));
    run(torchfea_function_StaticImplicitSolver_add_step(p_solver, step, p_parent));

    torchfea_destroy_WorkCondition(step);
    torchfea_destroy_LoadParameters(parameters);
    torchfea_destroy_Tensor(value);
}

/// Solves the pressure routes and differentiates the first route's final rotation.
/// @param[in] argc Argument count including the executable.
/// @param[in] argv Optional input deck, output directory and worker device.
/// @return EXIT_SUCCESS on convergence and export.
int main(int argc, char **argv)
{
    const char *input = argc > 1 ? argv[1] : "example/models/pressure_c3d4.inp";
    const char *output = argc > 2 ? argv[2] : "build/example/output/pressure_test";
    const char *device = argc > 3 ? argv[3] : "cuda";
    const char *devices[] = {"cpu", "cpu", device, device};

    char *log_path = output_path(output, "pressure_test.log");
    run(torchfea_function_Logging_enable_logging(TORCHFEA_LOG_INFO, log_path, TORCHFEA_LOG_DEBUG));
    free(log_path);
    printf("Reading %s\n", input);

    /* Import the part, then define the assembly explicitly. */
    torchfea_handle_fea_inp *inp;
    torchfea_handle_part_definition *part_def;
    run(torchfea_function_FeaInp_from_inp(input, &inp));
    run(torchfea_function_FeaInp_to_part(inp, "final_model", &part_def));
    torchfea_destroy_FeaInp(inp);

    torchfea_handle_assembly_definition *model;
    run(torchfea_create_AssemblyDefinition(&model));
    run(torchfea_function_AssemblyDefinition_set_part(model, "final_model", part_def));
    torchfea_destroy_PartDefinition(part_def);

    torchfea_handle_instance_definition *instance;
    run(torchfea_create_InstanceDefinition("final_model", NULL, NULL, &instance));
    run(torchfea_function_AssemblyDefinition_set_instance(model, "final_model-1", instance));
    torchfea_destroy_InstanceDefinition(instance);

    couple_head(model, "final_model-1", "surface_0_Head", 80.);
    fix_nodes(model, "fixed", "final_model-1", "surface_0_Bottom");

    torchfea_handle_load_definition *load;
    run(torchfea_create_PressureDefinition("final_model-1", "surface_1_All", &load));
    run(torchfea_function_AssemblyDefinition_set_load(model, "pressure", load));
    torchfea_destroy_LoadDefinition(load);

    /* Each route starts at zero and continues from 0.04 to 0.06 kPa. */
    torchfea_static_options options;
    run(torchfea_function_StaticOptions_get_defaults(&options));
    options.m_tolerance = 1e-8;
    options.m_worker_devices = devices;
    options.m_worker_count = 4;
    torchfea_handle_fea_controller *controller;
    run(torchfea_create_FEAController(model, &options, &controller));
    torchfea_destroy_AssemblyDefinition(model);
    torchfea_handle_static_implicit_solver *solver;
    run(torchfea_function_FEAController_get_solver(controller, &solver));
    for (int route = 1; route <= 4; ++route)
    {
        char root[32], target[32];
        snprintf(root, sizeof(root), "route_%d_0.04kPa", route);
        snprintf(target, sizeof(target), "route_%d_0.06kPa", route);
        add_pressure_step(solver, root, 0.04, NULL);
        add_pressure_step(solver, target, 0.06, root);
    }
    char *model_path = output_path(output, "pressure.tfea");
    run(torchfea_function_FEAController_save_model(controller, model_path));
    free(model_path);

    /* Solve all routes and export the final equilibrium of the first route. */
    printf("Solving with workers cpu, cpu, %s, %s...\n", device, device);
    run(torchfea_function_FEAController_solve(controller, NULL));
    const char *step = "route_1_0.06kPa";
    torchfea_handle_static_result *result;
    torchfea_result_info info;
    run(torchfea_function_StaticImplicitSolver_get_result(solver, step, &result));
    char *result_path = output_path(output, "pressure.tres");
    run(torchfea_function_StaticResult_save(result, result_path));
    free(result_path);
    torchfea_function_StaticResult_get_info(result, &info);
    printf("Converged: %s; load factor: %.12g\n", info.m_converged ? "yes" : "no", info.m_factor);
    if (!info.m_converged)
    {
        torchfea_destroy_StaticResult(result);
        torchfea_destroy_FEAController(controller);
        return EXIT_FAILURE;
    }

    torchfea_handle_assembly *assembly;
    run(torchfea_function_FEAController_get_assembly(controller, &assembly));
    /* Differentiate Ry with respect to every original node coordinate. */
    torchfea_handle_part *part;
    torchfea_handle_tensor *nodes, *gradient;
    torchfea_handle_static_sensitivity_analyzer *analyzer;
    run(torchfea_function_Assembly_get_part(assembly, "final_model", &part));
    torchfea_function_Part_get_nodes(part, &nodes);
    const torchfea_handle_assembly_definition *definition;
    run(torchfea_function_FEAController_get_definition(controller, &definition));
    run(torchfea_create_StaticSensitivityAnalyzer(definition, &analyzer));
    run(torchfea_function_StaticSensitivityAnalyzer_add_result(analyzer, result));
    run(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(analyzer, &step, 1, nodes, set_nodes, objective,
                                                                    NULL, &gradient));
    torchfea_destroy_StaticSensitivityAnalyzer(analyzer);
    write_sensitivity(output, "final_model", nodes, gradient);

    /* Reconstruct the full displacement field and read the physical rotation. */
    torchfea_handle_tensor *gc, *rgc, *rotation;
    double angle;
    run(torchfea_function_StaticResult_get_gc(result, &gc));
    run(torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc));
    run(reference_rotation(assembly, rgc, &rotation));
    run(torchfea_function_Tensor_copy_to_cpu(rotation, &angle, 1));
    printf("Head reference-point rotation about y: %.12g rad\n", angle);
    const char *instances[] = {"final_model-1"};
    write_displacements(output, "pressure", assembly, rgc, instances, 1);
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(rotation);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(result);

    printf("Saved displacements and sensitivities to %s\n", output);

    torchfea_destroy_Tensor(gradient);
    torchfea_destroy_Tensor(nodes);
    torchfea_destroy_FEAController(controller);
    return EXIT_SUCCESS;
}
