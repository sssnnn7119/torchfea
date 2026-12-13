#include "model.h"
#include "output.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    const char *input = argc > 1 ? argv[1] : "example/models/contact_c3d4_c3d8.inp";
    const char *output = argc > 2 ? argv[2] : "build/example/output/contact_test";
    const char *device = argc > 3 ? argv[3] : "cpu";
    char *log_path = output_path(output, "contact_test.log");
    run(torchfea_function_Logging_enable_logging(TORCHFEA_LOG_INFO, log_path, TORCHFEA_LOG_DEBUG));
    free(log_path);

    torchfea_handle_fea_inp *deck;
    torchfea_handle_assembly_definition *model;
    torchfea_handle_work_condition *step;
    run(torchfea_function_FeaInp_from_inp(input, &deck));
    run(torchfea_create_AssemblyDefinition(&model));
    run(torchfea_create_WorkCondition("contact", &step));

    torchfea_handle_part_definition *actuator;
    run(torchfea_function_FeaInp_to_part(deck, "final_model", &actuator));
    add_instance(model, actuator, "final_model", NULL, NULL);
    torchfea_destroy_PartDefinition(actuator);
    fix_nodes(model, "base", "final_model", "surface_0_Bottom");

    torchfea_handle_part_definition *block;
    run(torchfea_function_FeaInp_to_part(deck, "Part-2", &block));
    torchfea_destroy_FeaInp(deck);
    torchfea_handle_tensor *translation = vector3(0., 0., 40.);
    torchfea_handle_tensor *rotation = vector3(0., 0., 0.1);
    add_instance(model, block, "Part-2", translation, rotation);
    torchfea_destroy_Tensor(rotation);
    torchfea_destroy_Tensor(translation);
    torchfea_destroy_PartDefinition(block);
    fix_nodes(model, "fixed_block", "Part-2", "fix");
    couple_head(model, "final_model", "surface_0_Head", 80.);
    add_pressure(model, step, "final_model", "surface_1_All", 0.02);

    torchfea_handle_load_definition *contact;
    run(torchfea_create_ContactDefinition("final_model", "Part-2", "surface_0_All", "surfaceblock", 1., 256, &contact));
    run(torchfea_function_AssemblyDefinition_set_load(model, "contact", contact));
    torchfea_destroy_LoadDefinition(contact);

    torchfea_handle_tensor *distance = scalar(1e-5), *factor = scalar(40.);
    torchfea_handle_tensor *start = scalar(-0.4), *end = scalar(-0.85);
    torchfea_handle_tensor *threshold = scalar(1.5), *ratio = scalar(0.9);
    torchfea_handle_load_parameters *parameters;
    run(torchfea_create_ContactParameters(distance, factor, start, end, threshold, ratio, &parameters));
    torchfea_destroy_Tensor(distance);
    torchfea_destroy_Tensor(factor);
    torchfea_destroy_Tensor(start);
    torchfea_destroy_Tensor(end);
    torchfea_destroy_Tensor(threshold);
    torchfea_destroy_Tensor(ratio);
    run(torchfea_function_WorkCondition_set_load_parameters(step, "contact", parameters));
    torchfea_destroy_LoadParameters(parameters);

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

    char *path = output_path(output, "contact.tfea");
    run(torchfea_function_FEAController_save_model(controller, path));
    free(path);
    run(torchfea_function_FEAController_solve(controller, NULL));
    const char *instances[] = {"final_model", "Part-2"};
    double head[6];
    save_result(output, "contact", controller, instances, 2, head);
    torchfea_destroy_FEAController(controller);
    return EXIT_SUCCESS;
}
