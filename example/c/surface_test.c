#include "model.h"
#include "output.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    const char *input = argc > 1 ? argv[1] : "example/models/surface_c3d8.inp";
    const char *output = argc > 2 ? argv[2] : "build/example/output/surface_test";
    const char *device = argc > 3 ? argv[3] : "cpu";
    char *log_path = output_path(output, "surface_test.log");
    run(torchfea_function_Logging_enable_logging(TORCHFEA_LOG_INFO, log_path, TORCHFEA_LOG_DEBUG));
    free(log_path);

    torchfea_handle_fea_inp *deck;
    torchfea_handle_assembly_definition *model;
    torchfea_handle_work_condition *step;
    run(torchfea_function_FeaInp_from_inp(input, &deck));
    run(torchfea_create_AssemblyDefinition(&model));
    run(torchfea_create_WorkCondition("surface", &step));

    torchfea_handle_part_definition *actuator;
    run(torchfea_function_FeaInp_to_part(deck, "final_model", &actuator));
    add_instance(model, actuator, "final_model", NULL, NULL);
    torchfea_destroy_PartDefinition(actuator);
    fix_nodes(model, "base", "final_model", "surface_0_Bottom");

    torchfea_handle_part_definition *block;
    run(torchfea_function_FeaInp_to_part(deck, "Part-2", &block));
    torchfea_destroy_FeaInp(deck);
    torchfea_handle_tensor *translation = vector3(40., 0., 0.);
    add_instance(model, block, "Part-2", translation, NULL);
    torchfea_destroy_Tensor(translation);
    torchfea_destroy_PartDefinition(block);
    fix_nodes(model, "fixed_block", "Part-2", "fix");
    add_pressure(model, step, "Part-2", "surfacepressure", 0.0005);

    torchfea_static_options options;
    run(torchfea_function_StaticOptions_get_defaults(&options));
    options.m_tolerance = 1e-3;
    options.m_worker_devices = &device;
    options.m_worker_count = 1;
    torchfea_handle_fea_controller *controller;
    torchfea_handle_static_implicit_solver *solver;
    run(torchfea_create_FEAController(model, &options, &controller));
    run(torchfea_function_FEAController_get_solver(controller, &solver));
    run(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    torchfea_destroy_WorkCondition(step);
    torchfea_destroy_AssemblyDefinition(model);

    char *path = output_path(output, "surface.tfea");
    run(torchfea_function_FEAController_save_model(controller, path));
    free(path);
    run(torchfea_function_FEAController_solve(controller, NULL));
    const char *instances[] = {"Part-2"};
    save_result(output, "surface", controller, instances, 1, NULL);
    torchfea_destroy_FEAController(controller);
    return EXIT_SUCCESS;
}
