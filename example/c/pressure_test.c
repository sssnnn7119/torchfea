#include "model.h"
#include "output.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef TORCHFEA_ENABLE_SENSITIVITY
/// Fixed C3D4 topology and rotations reported by the two-step objective.
typedef struct PressureAnalysis
{
    int64_t *m_connectivity; ///< Original node indices in element order.
    size_t m_index_count;    ///< Number of entries in the connectivity matrix.
    double m_rotations[2];   ///< RP1 rotations in preload and final step order.
} PressureAnalysis;

/// Rebuilds the part with differentiable coordinates and Neo-Hookean constants.
/// @param[in,out] p_definition Temporary assembly definition for this analysis.
/// @param[in] p_design Flattened source coordinates followed by mu and kappa.
/// @param[in] p_context Original C3D4 connectivity.
/// @return Status of the part replacement.
static torchfea_status apply_design(torchfea_handle_assembly_definition *p_definition,
                                    const torchfea_handle_tensor *p_design, void *p_context)
{
    const PressureAnalysis *analysis = p_context;
    const int64_t shape[] = {-1, 3};
    torchfea_handle_tensor *coordinates, *nodes, *mu, *kappa;
    run(torchfea_function_Tensor_slice(p_design, 0, 0, -2, &coordinates));
    run(torchfea_function_Tensor_reshape(coordinates, shape, 2, &nodes));
    run(torchfea_function_Tensor_select(p_design, 0, -2, &mu));
    run(torchfea_function_Tensor_select(p_design, 0, -1, &kappa));

    /* The original block assigns material_0 to every tetrahedron. */
    torchfea_handle_material_definition *material;
    torchfea_handle_element_definition *element;
    torchfea_handle_part_definition *part;
    run(torchfea_create_NeoHookeanDefinition(mu, kappa, &material));
    run(torchfea_create_C3D4Definition(analysis->m_connectivity, analysis->m_index_count, material, &element));
    run(torchfea_function_AssemblyDefinition_get_part(p_definition, "final_model", &part));
    run(torchfea_function_PartDefinition_set_parameters(part, nodes));
    run(torchfea_function_PartDefinition_set_element(part, "C3D4", element));
    const torchfea_status status = torchfea_function_AssemblyDefinition_set_part(p_definition, "final_model", part);

    torchfea_destroy_PartDefinition(part);
    torchfea_destroy_ElementDefinition(element);
    torchfea_destroy_MaterialDefinition(material);
    torchfea_destroy_Tensor(kappa);
    torchfea_destroy_Tensor(mu);
    torchfea_destroy_Tensor(nodes);
    torchfea_destroy_Tensor(coordinates);
    return status;
}

/// Evaluates J = Ry(0.06 kPa) - Ry(0.04 kPa) on one computation graph.
/// @param[in] p_states Equilibria of the first pressure route in loading order.
/// @param[in] p_count Number of selected equilibria.
/// @param[out] p_context Receives each rotation for reporting.
/// @param[out] p_value Differentiable rotation increment in radians.
/// @return Status of the rotation difference.
static torchfea_status objective(const torchfea_handle_static_sensitivity_state *const *p_states, size_t p_count,
                                 void *p_context, torchfea_handle_tensor **p_value)
{
    PressureAnalysis *analysis = p_context;
    torchfea_handle_tensor *rotation[2];
    if (p_count != 2)
    {
        return TORCHFEA_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < p_count; ++i)
    {
        const torchfea_handle_assembly *assembly;
        torchfea_handle_tensor *gc, *rgc;
        int64_t begin, end;
        run(torchfea_function_StaticSensitivityState_apply(p_states[i], &assembly));
        run(torchfea_function_StaticSensitivityState_get_gc(p_states[i], &gc));
        run(torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc));
        run(torchfea_function_Assembly_get_rgc_slice(assembly, "RP1", &begin, &end));
        run(torchfea_function_Tensor_select(rgc, 0, begin + 4, &rotation[i]));
        run(torchfea_function_Tensor_copy_to_cpu(rotation[i], &analysis->m_rotations[i], 1));
        torchfea_destroy_Tensor(rgc);
        torchfea_destroy_Tensor(gc);
    }
    torchfea_handle_tensor *minus_one = scalar(-1.), *negative_preload;
    run(torchfea_function_Tensor_mul(rotation[0], minus_one, &negative_preload));
    const torchfea_status status = torchfea_function_Tensor_add(rotation[1], negative_preload, p_value);
    torchfea_destroy_Tensor(negative_preload);
    torchfea_destroy_Tensor(minus_one);
    torchfea_destroy_Tensor(rotation[1]);
    torchfea_destroy_Tensor(rotation[0]);
    return status;
}

/// Differentiates the rotation increment with respect to all source coordinates, mu and kappa.
/// @param[in] p_definition Model used for both equilibria.
/// @param[in] p_steps Preload and final step names.
/// @param[in] p_results Converged results in the same order.
/// @param[in] p_output Output directory for the two gradient tables.
static void analyze(const torchfea_handle_assembly_definition *p_definition, const char *const *p_steps,
                    torchfea_handle_static_result *const *p_results, const char *p_output)
{
    torchfea_handle_part_definition *part;
    torchfea_handle_element_definition *element;
    torchfea_handle_material_definition *material;
    torchfea_handle_tensor *nodes, *connectivity, *mu, *kappa;
    run(torchfea_function_AssemblyDefinition_get_part(p_definition, "final_model", &part));
    run(torchfea_function_PartDefinition_get_nodes(part, &nodes));
    run(torchfea_function_PartDefinition_get_element(part, "C3D4", &element));
    run(torchfea_function_ElementDefinition_get_connectivity(element, &connectivity));
    run(torchfea_function_ElementDefinition_get_material(element, "material_0", &material));
    run(torchfea_function_NeoHookeanDefinition_get_mu(material, &mu));
    run(torchfea_function_NeoHookeanDefinition_get_kappa(material, &kappa));
    torchfea_destroy_MaterialDefinition(material);
    torchfea_destroy_ElementDefinition(element);
    torchfea_destroy_PartDefinition(part);

    PressureAnalysis analysis;
    size_t count;
    run(torchfea_function_Tensor_get_numel(nodes, &count));
    run(torchfea_function_Tensor_get_numel(connectivity, &analysis.m_index_count));
    analysis.m_connectivity = malloc(analysis.m_index_count * sizeof(int64_t));
    double *values = malloc((count + 2) * sizeof(double));
    double *derivatives = malloc((count + 2) * sizeof(double));
    if (!analysis.m_connectivity || !values || !derivatives)
    {
        exit(EXIT_FAILURE);
    }
    run(torchfea_function_Tensor_copy_indices_to_cpu(connectivity, analysis.m_connectivity, analysis.m_index_count));
    run(torchfea_function_Tensor_copy_to_cpu(nodes, values, count));
    run(torchfea_function_Tensor_copy_to_cpu(mu, values + count, 1));
    run(torchfea_function_Tensor_copy_to_cpu(kappa, values + count + 1, 1));
    torchfea_destroy_Tensor(connectivity);
    torchfea_destroy_Tensor(nodes);
    torchfea_destroy_Tensor(mu);
    torchfea_destroy_Tensor(kappa);

    const int64_t size = (int64_t)count + 2;
    torchfea_handle_tensor *design, *gradient;
    torchfea_handle_static_sensitivity_analyzer *analyzer;
    run(torchfea_create_Tensor(values, count + 2, &size, 1, &design));
    run(torchfea_create_StaticSensitivityAnalyzer(p_definition, &analyzer));
    run(torchfea_function_StaticSensitivityAnalyzer_add_result(analyzer, p_results[0]));
    run(torchfea_function_StaticSensitivityAnalyzer_add_result(analyzer, p_results[1]));
    run(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(analyzer, p_steps, 2, design, apply_design,
                                                                    objective, &analysis, &gradient));
    run(torchfea_function_Tensor_copy_to_cpu(gradient, derivatives, count + 2));
    torchfea_destroy_StaticSensitivityAnalyzer(analyzer);
    torchfea_destroy_Tensor(gradient);
    torchfea_destroy_Tensor(design);
    free(analysis.m_connectivity);

    const double *ry = analysis.m_rotations;
    printf("RP1 Ry(0.04 kPa) = %.12g rad, Ry(0.06 kPa) = %.12g rad\n", ry[0], ry[1]);
    printf("J = %.12g rad, dJ/dmu = %.12g, dJ/dkappa = %.12g\n", ry[1] - ry[0], derivatives[count],
           derivatives[count + 1]);
    write_sensitivity(p_output, "final_model", "C3D4", "material_0", values, derivatives, count);
    free(derivatives);
    free(values);
}
#endif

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

/// Solves the pressure routes and differentiates the first route's rotation increment.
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

    /* Solve all routes and retain the first route's two equilibria. */
    printf("Solving with workers cpu, cpu, %s, %s...\n", device, device);
    run(torchfea_function_FEAController_solve(controller));
    const char *steps[] = {"route_1_0.04kPa", "route_1_0.06kPa"};
    const char *files[] = {"pressure_preload.tres", "pressure.tres"};
    torchfea_handle_static_result *results[2] = {NULL, NULL};
    for (size_t i = 0; i < 2; ++i)
    {
        torchfea_result_info info;
        run(torchfea_function_StaticImplicitSolver_get_result(solver, steps[i], &results[i]));
        run(torchfea_function_StaticResult_get_info(results[i], &info));
        if (!info.m_converged)
        {
            fprintf(stderr, "%s did not converge.\n", steps[i]);
            torchfea_destroy_StaticResult(results[0]);
            torchfea_destroy_StaticResult(results[1]);
            torchfea_destroy_FEAController(controller);
            return EXIT_FAILURE;
        }
    }
    for (size_t i = 0; i < 2; ++i)
    {
        char *path = output_path(output, files[i]);
        run(torchfea_function_StaticResult_save(results[i], path));
        free(path);
    }

#ifdef TORCHFEA_ENABLE_SENSITIVITY
    const torchfea_handle_assembly_definition *definition;
    run(torchfea_function_FEAController_get_definition(controller, &definition));
    analyze(definition, steps, results, output);
#endif

    /* Export the final displacement field. */
    const char *instances[] = {"final_model-1"};
    torchfea_handle_assembly *assembly;
    torchfea_handle_tensor *gc, *rgc;
    run(torchfea_function_FEAController_get_assembly(controller, &assembly));
    run(torchfea_function_StaticResult_get_gc(results[1], &gc));
    run(torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc));
    write_displacements(output, "pressure", assembly, rgc, instances, 1);
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(results[1]);
    torchfea_destroy_StaticResult(results[0]);
    torchfea_destroy_FEAController(controller);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    printf("Saved displacements and sensitivities to %s\n", output);
#else
    printf("Saved displacements to %s\n", output);
#endif
    return EXIT_SUCCESS;
}
