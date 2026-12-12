#include "output.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void run(torchfea_status p_status)
{
    if (p_status != TORCHFEA_OK)
    {
        fprintf(stderr, "%s\n", torchfea_function_Error_get_last_error());
        exit(EXIT_FAILURE);
    }
}

char *output_path(const char *p_directory, const char *p_file)
{
    const size_t length = strlen(p_directory) + strlen(p_file) + 2;
    char *path = malloc(length);
    if (!path)
    {
        exit(EXIT_FAILURE);
    }
    snprintf(path, length, "%s/%s", p_directory, p_file);
    return path;
}

static double write_rows(FILE *p_file, const char *p_part, const torchfea_handle_tensor *p_nodes,
                         const torchfea_handle_tensor *p_field)
{
    const int64_t *shape;
    size_t rank;
    run(torchfea_function_Tensor_get_shape(p_nodes, &shape, &rank));
    const size_t count = (size_t)shape[0] * 3;
    double *nodes = malloc(count * sizeof(double));
    double *field = malloc(count * sizeof(double));
    if (!nodes || !field)
    {
        exit(EXIT_FAILURE);
    }
    run(torchfea_function_Tensor_copy_to_cpu(p_nodes, nodes, count));
    run(torchfea_function_Tensor_copy_to_cpu(p_field, field, count));

    double maximum = field[0];
    for (size_t i = 0; i < count; i += 3)
    {
        maximum = field[i] > maximum ? field[i] : maximum;
        fprintf(p_file, "%s,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                p_part, i / 3, nodes[i], nodes[i + 1], nodes[i + 2], field[i], field[i + 1], field[i + 2]);
    }
    free(nodes);
    free(field);
    return maximum;
}

void write_csv(const char *p_directory, const char *p_file, const char *p_columns,
               const torchfea_handle_tensor *p_nodes, const torchfea_handle_tensor *p_field)
{
    char *path = output_path(p_directory, p_file);
    FILE *file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "part,node_index,x,y,z,%s\n", p_columns);
    write_rows(file, "final_model", p_nodes, p_field);
    if (ferror(file) || fclose(file) != 0)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    free(path);
}

void save_result(const char *p_output, const char *p_name, torchfea_handle_fea_controller *p_controller,
                 const char *const *p_instances, size_t p_count, double *p_head)
{
    torchfea_handle_static_implicit_solver *solver;
    torchfea_handle_static_result *result;
    torchfea_result_info info;
    run(torchfea_function_FEAController_get_solver(p_controller, &solver));
    run(torchfea_function_StaticImplicitSolver_get_result(solver, p_name, &result));
    run(torchfea_function_StaticResult_get_info(result, &info));
    char filename[80];
    snprintf(filename, sizeof(filename), "%s.tres", p_name);
    char *path = output_path(p_output, filename);
    run(torchfea_function_StaticResult_save(result, path));
    free(path);
    if (!info.m_converged)
    {
        fprintf(stderr, "%s stopped at load factor %.12g\n", p_name, info.m_factor);
        exit(EXIT_FAILURE);
    }

    torchfea_handle_assembly *assembly;
    torchfea_handle_assembly_runtime *runtime;
    torchfea_handle_tensor *gc, *rgc;
    run(torchfea_function_FEAController_get_assembly(p_controller, &assembly));
    run(torchfea_function_Assembly_get_runtime(assembly, info.m_execution_device, &runtime));
    run(torchfea_function_StaticResult_get_gc(result, &gc));
    run(torchfea_function_AssemblyRuntime_gc_to_rgc(runtime, gc, &rgc));

    snprintf(filename, sizeof(filename), "%s_displacements.csv", p_name);
    path = output_path(p_output, filename);
    FILE *file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "part,node_index,x,y,z,ux,uy,uz\n");
    for (size_t i = 0; i < p_count; ++i)
    {
        const torchfea_handle_instance_runtime *instance;
        torchfea_handle_tensor *nodes, *displacement;
        int64_t begin, end;
        run(torchfea_function_AssemblyRuntime_get_instance(runtime, p_instances[i], &instance));
        run(torchfea_function_InstanceRuntime_get_nodes(instance, &nodes));
        run(torchfea_function_AssemblyRuntime_get_rgc_slice(runtime, p_instances[i], &begin, &end));
        run(torchfea_function_Tensor_slice(rgc, 0, begin, end, &displacement));
        const double maximum = write_rows(file, p_instances[i], nodes, displacement);
        printf("%s max Ux = %.12g\n", p_instances[i], maximum);
        torchfea_destroy_Tensor(displacement);
        torchfea_destroy_Tensor(nodes);
    }
    if (ferror(file) || fclose(file) != 0)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    free(path);
    if (p_head)
    {
        int64_t begin, end;
        torchfea_handle_tensor *head;
        run(torchfea_function_AssemblyRuntime_get_rgc_slice(runtime, "RP1", &begin, &end));
        run(torchfea_function_Tensor_slice(rgc, 0, begin, end, &head));
        run(torchfea_function_Tensor_copy_to_cpu(head, p_head, 6));
        printf("RP1 [ux, uy, uz, rx, ry, rz] = [%.12g, %.12g, %.12g, %.12g, %.12g, %.12g]\n",
               p_head[0], p_head[1], p_head[2], p_head[3], p_head[4], p_head[5]);
        torchfea_destroy_Tensor(head);
    }
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(result);
}
