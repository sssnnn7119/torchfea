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

void write_csv(const char *p_directory, const char *p_file, const char *p_columns,
               const torchfea_handle_tensor *p_nodes, const torchfea_handle_tensor *p_field)
{
    const int64_t *shape;
    size_t rank;
    run(torchfea_function_Tensor_get_shape(p_nodes, &shape, &rank));
    const size_t count = (size_t)shape[0] * 3;
    double *nodes = malloc(count * sizeof(double));
    double *field = malloc(count * sizeof(double));
    run(torchfea_function_Tensor_copy_to_cpu(p_nodes, nodes, count));
    run(torchfea_function_Tensor_copy_to_cpu(p_field, field, count));

    char *path = output_path(p_directory, p_file);
    FILE *file = fopen(path, "w");
    if (!file)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    fprintf(file, "part,node_index,x,y,z,%s\n", p_columns);
    for (size_t i = 0; i < count; i += 3)
    {
        fprintf(file, "final_model,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                i / 3, nodes[i], nodes[i + 1], nodes[i + 2], field[i], field[i + 1], field[i + 2]);
    }
    if (ferror(file) || fclose(file) != 0)
    {
        perror(path);
        exit(EXIT_FAILURE);
    }
    free(path);
    free(nodes);
    free(field);
}
