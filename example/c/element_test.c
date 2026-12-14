#include "model.h"
#include "output.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void add_end_sets(torchfea_handle_part_definition *p_part)
{
    torchfea_handle_tensor *nodes;
    const int64_t *shape;
    size_t rank;
    run(torchfea_function_PartDefinition_get_nodes(p_part, &nodes));
    run(torchfea_function_Tensor_get_shape(nodes, &shape, &rank));
    const size_t count = (size_t)shape[0];
    double *coordinates = malloc(count * 3 * sizeof(double));
    int64_t *bottom = malloc(count * sizeof(int64_t));
    int64_t *top = malloc(count * sizeof(int64_t));
    if (!coordinates || !bottom || !top)
    {
        exit(EXIT_FAILURE);
    }
    run(torchfea_function_Tensor_copy_to_cpu(nodes, coordinates, 3 * count));
    torchfea_destroy_Tensor(nodes);
    size_t bottom_count = 0, top_count = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const double z = coordinates[3 * i + 2];
        if (fabs(z) < 0.1)
        {
            bottom[bottom_count++] = (int64_t)i;
        }
        if (fabs(z - 100.) < 0.1)
        {
            top[top_count++] = (int64_t)i;
        }
    }
    run(torchfea_function_PartDefinition_set_node_set(p_part, "bottom", bottom, bottom_count));
    run(torchfea_function_PartDefinition_set_node_set(p_part, "top", top, top_count));
    free(top);
    free(bottom);
    free(coordinates);
}

static void solve_element(const char *p_input, const char *p_output, const char *p_device, const char *p_element,
                          double *p_head)
{
    char name[32], filename[40];
    snprintf(name, sizeof(name), "element_c3d%s", p_element + 3);
    snprintf(filename, sizeof(filename), "%s.inp", name);
    char *input = output_path(p_input, filename);
    torchfea_handle_fea_inp *deck;
    torchfea_handle_part_definition *part;
    run(torchfea_function_FeaInp_from_inp(input, &deck));
    free(input);
    run(torchfea_function_FeaInp_to_part(deck, "Part-1", &part));
    torchfea_destroy_FeaInp(deck);
    add_end_sets(part);

    torchfea_handle_assembly_definition *model;
    run(torchfea_create_AssemblyDefinition(&model));
    add_instance(model, part, "Part-1", NULL, NULL);
    torchfea_destroy_PartDefinition(part);
    fix_nodes(model, "base", "Part-1", "bottom");
    couple_head(model, "Part-1", "top", 100.);

    torchfea_handle_load_definition *load;
    run(torchfea_create_BodyForceDefinition("Part-1", p_element, &load));
    run(torchfea_function_AssemblyDefinition_set_load(model, "body_force", load));
    torchfea_destroy_LoadDefinition(load);
    torchfea_handle_tensor *density = vector3(9.8e-6, 0., 0.);
    torchfea_handle_load_parameters *force;
    torchfea_handle_work_condition *step;
    run(torchfea_create_BodyForceParameters(density, &force));
    run(torchfea_create_WorkCondition(name, &step));
    run(torchfea_function_WorkCondition_set_load_parameters(step, "body_force", force));
    torchfea_destroy_LoadParameters(force);
    torchfea_destroy_Tensor(density);
    snprintf(filename, sizeof(filename), "%s.tfea", name);

    torchfea_static_options options;
    run(torchfea_function_StaticOptions_get_defaults(&options));
    options.m_tolerance = 1e-6;
    options.m_worker_devices = &p_device;
    options.m_worker_count = 1;
    torchfea_handle_fea_controller *controller;
    torchfea_handle_static_implicit_solver *solver;
    run(torchfea_create_FEAController(model, &options, &controller));
    run(torchfea_function_FEAController_get_solver(controller, &solver));
    run(torchfea_function_StaticImplicitSolver_add_step(solver, step, NULL));
    torchfea_destroy_WorkCondition(step);
    torchfea_destroy_AssemblyDefinition(model);

    char *path = output_path(p_output, filename);
    run(torchfea_function_FEAController_save_model(controller, path));
    free(path);
    run(torchfea_function_FEAController_solve(controller, NULL));
    const char *instances[] = {"Part-1"};
    save_result(p_output, name, controller, instances, 1, p_head);
    torchfea_destroy_FEAController(controller);
}

int main(int argc, char **argv)
{
    const char *input = argc > 1 ? argv[1] : "example/models";
    const char *output = argc > 2 ? argv[2] : "build/example/output/element_test";
    const char *device = argc > 3 ? argv[3] : "cpu";
    char *log_path = output_path(output, "element_test.log");
    run(torchfea_function_Logging_enable_logging(TORCHFEA_LOG_INFO, log_path, TORCHFEA_LOG_DEBUG));
    free(log_path);

    const char *elements[] = {"C3D10", "C3D15", "C3D20", "C3D4", "C3D6", "C3D8"};
    char *path = output_path(output, "element_results.csv");
    FILE *summary = fopen(path, "w");
    if (!summary)
    {
        perror(path);
        return EXIT_FAILURE;
    }
    free(path);
    fprintf(summary, "element,ux,uy,uz,rx,ry,rz\n");
    for (size_t i = 0; i < sizeof(elements) / sizeof(elements[0]); ++i)
    {
        printf("Solving %s\n", elements[i]);
        double head[6];
        solve_element(input, output, device, elements[i], head);
        fprintf(summary, "%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", elements[i], head[0], head[1], head[2], head[3],
                head[4], head[5]);
    }
    if (ferror(summary) || fclose(summary) != 0)
    {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
