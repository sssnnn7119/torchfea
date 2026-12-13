#include "torchfea.h"
#include "output.h"

#include <stdio.h>
#include <stdlib.h>

static torchfea_status set_nodes(torchfea_handle_assembly *p_assembly,
                                 const torchfea_handle_tensor *p_nodes, void *p_context)
{
    (void)p_context;
    torchfea_handle_part *part;
    const torchfea_status status = torchfea_function_Assembly_get_part(p_assembly, "final_model", &part);
    if (status != TORCHFEA_OK)
    {
        return status;
    }
    return torchfea_function_Part_set_parameters(part, p_nodes);
}

/* RP1 has three translations followed by three rotations. Ry is component 4. */
static torchfea_status reference_rotation(const torchfea_handle_assembly_runtime *p_runtime,
                                          const torchfea_handle_tensor *p_gc,
                                          torchfea_handle_tensor **p_rotation)
{
    int64_t begin, end;
    torchfea_handle_tensor *rgc;
    torchfea_status status = torchfea_function_AssemblyRuntime_get_rgc_slice(p_runtime, "RP1", &begin, &end);
    if (status != TORCHFEA_OK)
    {
        return status;
    }
    status = torchfea_function_AssemblyRuntime_gc_to_rgc(p_runtime, p_gc, &rgc);
    if (status != TORCHFEA_OK)
    {
        return status;
    }
    status = torchfea_function_Tensor_select(rgc, 0, begin + 4, p_rotation);
    torchfea_destroy_Tensor(rgc);
    return status;
}

static torchfea_status objective(const torchfea_handle_static_sensitivity_state *const *p_states,
                                 size_t p_count, void *p_context, torchfea_handle_tensor **p_rotation)
{
    (void)p_count;
    (void)p_context;
    const torchfea_handle_assembly_runtime *runtime;
    torchfea_handle_tensor *gc;
    torchfea_function_StaticSensitivityState_get_runtime(p_states[0], &runtime);
    torchfea_function_StaticSensitivityState_get_gc(p_states[0], &gc);
    const torchfea_status status = reference_rotation(runtime, gc, p_rotation);
    torchfea_destroy_Tensor(gc);
    return status;
}

static void add_pressure_step(torchfea_handle_static_implicit_solver *p_solver,
                              const char *p_step, double p_pressure, const char *p_parent)
{
    torchfea_handle_tensor *value;
    torchfea_handle_load_parameters *parameters;
    torchfea_handle_work_condition *step;
    run(torchfea_create_Tensor(&p_pressure, 1, NULL, 0, &value));
    run(torchfea_create_PressureParameters(value, &parameters));
    run(torchfea_create_WorkCondition(p_step, &step));
    run(torchfea_function_WorkCondition_set_load_parameters(step, "pressure", parameters));
    run(torchfea_function_StaticImplicitSolver_add_step(p_solver, step, p_parent));

    torchfea_destroy_WorkCondition(step);
    torchfea_destroy_LoadParameters(parameters);
    torchfea_destroy_Tensor(value);
}

static void write_displacements(const char *p_output, const torchfea_handle_assembly_runtime *p_runtime,
                                const torchfea_handle_tensor *p_gc)
{
    const torchfea_handle_instance_runtime *instance;
    torchfea_handle_tensor *nodes, *rgc, *displacements;
    int64_t begin, end;
    run(torchfea_function_AssemblyRuntime_get_instance(p_runtime, "final_model-1", &instance));
    torchfea_function_InstanceRuntime_get_nodes(instance, &nodes);
    torchfea_function_AssemblyRuntime_get_rgc_slice(p_runtime, "final_model-1", &begin, &end);
    torchfea_function_AssemblyRuntime_gc_to_rgc(p_runtime, p_gc, &rgc);
    torchfea_function_Tensor_slice(rgc, 0, begin, end, &displacements);
    write_csv(p_output, "pressure_displacements.csv", "ux,uy,uz", nodes, displacements);
    torchfea_destroy_Tensor(displacements);
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(nodes);
}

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

    const double center[] = {0., 0., 80.};
    const int64_t shape[] = {3};
    torchfea_handle_tensor *node;
    torchfea_handle_reference_point_definition *point;
    run(torchfea_create_Tensor(center, 3, shape, 1, &node));
    run(torchfea_create_ReferencePointDefinition(node, &point));
    torchfea_destroy_Tensor(node);
    run(torchfea_function_AssemblyDefinition_set_reference_point(model, "RP1", point));
    torchfea_destroy_ReferencePointDefinition(point);

    torchfea_handle_constraint_definition *couple;
    run(torchfea_create_CoupleDefinition("final_model-1", "surface_0_Head", "RP1", &couple));
    run(torchfea_function_AssemblyDefinition_set_constraint(model, "head", couple));
    torchfea_destroy_ConstraintDefinition(couple);

    const int64_t fixed[] = {0, 1, 2};
    torchfea_handle_boundary_definition *boundary;
    run(torchfea_create_BoundaryConditionDefinition("final_model-1", "surface_0_Bottom", fixed, 3, &boundary));
    run(torchfea_function_AssemblyDefinition_set_boundary(model, "fixed", boundary));
    torchfea_destroy_BoundaryDefinition(boundary);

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

    /* Reconstruct the full displacement field and read the physical rotation. */
    torchfea_handle_assembly *assembly;
    torchfea_handle_assembly_runtime *runtime;
    torchfea_handle_tensor *gc, *rotation;
    double angle;
    torchfea_function_FEAController_get_assembly(controller, &assembly);
    run(torchfea_function_Assembly_get_runtime(assembly, info.m_execution_device, &runtime));
    torchfea_function_StaticResult_get_gc(result, &gc);
    run(reference_rotation(runtime, gc, &rotation));
    torchfea_function_Tensor_copy_to_cpu(rotation, &angle, 1);
    printf("Head reference-point rotation about y: %.12g rad\n", angle);
    write_displacements(output, runtime, gc);
    torchfea_destroy_Tensor(rotation);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(result);

    /* Differentiate Ry with respect to every original node coordinate. */
    torchfea_handle_part *part;
    torchfea_handle_tensor *nodes, *gradient;
    const torchfea_handle_static_sensitivity_analyzer *analyzer;
    run(torchfea_function_Assembly_get_part(assembly, "final_model", &part));
    torchfea_function_Part_get_nodes(part, &nodes);
    torchfea_function_FEAController_get_sensitivity_analyzer(controller, &analyzer);
    run(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(
        analyzer, &step, 1, nodes, set_nodes, objective, NULL, &gradient));
    write_csv(output, "pressure_sensitivity.csv", "dRy_dx,dRy_dy,dRy_dz", nodes, gradient);
    printf("Saved displacements and sensitivities to %s\n", output);

    torchfea_destroy_Tensor(gradient);
    torchfea_destroy_Tensor(nodes);
    torchfea_destroy_FEAController(controller);
    return EXIT_SUCCESS;
}
