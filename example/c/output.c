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

/// Writes coordinates and a matching three-component field.
/// @param[in,out] p_file Open CSV stream.
/// @param[in] p_name Name of the source part or instance.
/// @param[in] p_nodes Reference positions.
/// @param[in] p_field Field values in node order.
/// @param[in] p_count Number of coordinate entries, three per node.
/// @return Maximum first component.
static double write_rows(FILE *p_file, const char *p_name, const double *p_nodes, const double *p_field, size_t p_count)
{
    double maximum = p_field[0];
    for (size_t i = 0; i < p_count; i += 3)
    {
        maximum = p_field[i] > maximum ? p_field[i] : maximum;
        fprintf(p_file, "%s,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", p_name, i / 3, p_nodes[i], p_nodes[i + 1],
                p_nodes[i + 2], p_field[i], p_field[i + 1], p_field[i + 2]);
    }
    return maximum;
}

void write_sensitivity(const char *p_directory, const char *p_part, const char *p_element, const char *p_material,
                       const double *p_design, const double *p_gradient, size_t p_count)
{
    char *path = output_path(p_directory, "pressure_sensitivity.csv");
    FILE *file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "part,node_index,x,y,z,dJ_dx,dJ_dy,dJ_dz\n");
    write_rows(file, p_part, p_design, p_gradient, p_count);
    if (ferror(file) || fclose(file) != 0)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    free(path);

    path = output_path(p_directory, "pressure_material_sensitivity.csv");
    file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "part,element,material,mu,kappa,dJ_dmu,dJ_dkappa\n");
    fprintf(file, "%s,%s,%s,%.17g,%.17g,%.17g,%.17g\n", p_part, p_element, p_material, p_design[p_count],
            p_design[p_count + 1], p_gradient[p_count], p_gradient[p_count + 1]);
    if (ferror(file) || fclose(file) != 0)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    free(path);
}

void write_displacements(const char *p_output, const char *p_name, torchfea_handle_assembly *p_assembly,
                         const torchfea_handle_tensor *p_rgc, const char *const *p_instances, size_t p_count)
{
    char filename[80];
    snprintf(filename, sizeof(filename), "%s_displacements.csv", p_name);
    char *path = output_path(p_output, filename);
    FILE *file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "instance,node_index,x,y,z,ux,uy,uz\n");
    for (size_t i = 0; i < p_count; ++i)
    {
        const torchfea_handle_instance *instance;
        torchfea_handle_tensor *nodes, *displacement;
        int64_t begin, end;
        run(torchfea_function_Assembly_get_instance(p_assembly, p_instances[i], &instance));
        run(torchfea_function_Instance_get_nodes(instance, &nodes));
        run(torchfea_function_Assembly_get_rgc_slice(p_assembly, p_instances[i], &begin, &end));
        run(torchfea_function_Tensor_slice(p_rgc, 0, begin, end, &displacement));
        size_t count;
        run(torchfea_function_Tensor_get_numel(nodes, &count));
        double *data = malloc(2 * count * sizeof(double));
        if (!data)
        {
            exit(EXIT_FAILURE);
        }
        run(torchfea_function_Tensor_copy_to_cpu(nodes, data, count));
        run(torchfea_function_Tensor_copy_to_cpu(displacement, data + count, count));
        const double maximum = write_rows(file, p_instances[i], data, data + count, count);
        free(data);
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
    if (!info.m_converged)
    {
        fprintf(stderr, "%s did not converge.\n", p_name);
        torchfea_destroy_StaticResult(result);
        exit(EXIT_FAILURE);
    }
    char filename[80];
    snprintf(filename, sizeof(filename), "%s.tres", p_name);
    char *path = output_path(p_output, filename);
    run(torchfea_function_StaticResult_save(result, path));
    free(path);

    torchfea_handle_assembly *assembly;
    torchfea_handle_tensor *gc, *rgc;
    run(torchfea_function_FEAController_get_assembly(p_controller, &assembly));
    run(torchfea_function_StaticResult_get_gc(result, &gc));
    run(torchfea_function_Assembly_gc_to_rgc(assembly, gc, &rgc));

    write_displacements(p_output, p_name, assembly, rgc, p_instances, p_count);
    if (p_head)
    {
        int64_t begin, end;
        torchfea_handle_tensor *head;
        run(torchfea_function_Assembly_get_rgc_slice(assembly, "RP1", &begin, &end));
        run(torchfea_function_Tensor_slice(rgc, 0, begin, end, &head));
        run(torchfea_function_Tensor_copy_to_cpu(head, p_head, 6));
        printf("RP1 [ux, uy, uz, rx, ry, rz] = [%.12g, %.12g, %.12g, %.12g, %.12g, %.12g]\n", p_head[0], p_head[1],
               p_head[2], p_head[3], p_head[4], p_head[5]);
        torchfea_destroy_Tensor(head);
    }
    torchfea_destroy_Tensor(rgc);
    torchfea_destroy_Tensor(gc);
    torchfea_destroy_StaticResult(result);
}
