#include "torchfea.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            fprintf(stderr, "Line %d, %s failed. %s\n", __LINE__, #expr, torchfea_function_Error_get_last_error());    \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)
#define OK(call) CHECK((call) == TORCHFEA_OK)

int main(void)
{
    const int64_t cells[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const double value = .25;
    double copy;
    const char *name;
    size_t count;
    torchfea_handle_tensor *scalar, *factor;
    torchfea_handle_material_definition *base, *weighted;
    torchfea_handle_element_definition *block;
    torchfea_handle_element_energy_definition *energy;

    OK(torchfea_create_Tensor(&value, 1, NULL, 0, &scalar));
    OK(torchfea_create_LinearElasticDefinition(scalar, scalar, &base));
    OK(torchfea_create_WeightedMaterialDefinition(base, scalar, &weighted));
    torchfea_destroy_MaterialDefinition(base);
    OK(torchfea_function_WeightedMaterialDefinition_get_material(weighted, &base));
    OK(torchfea_function_MaterialDefinition_get_type(base, &name));
    CHECK(strcmp(name, "LinearElastic") == 0);
    torchfea_destroy_MaterialDefinition(base);
    OK(torchfea_create_C3D8Definition(cells, 8, weighted, &block));
    torchfea_destroy_MaterialDefinition(weighted);

    OK(torchfea_create_FSkewPenaltyDefinition(scalar, &energy));
    torchfea_destroy_Tensor(scalar);
    OK(torchfea_function_Element3DDefinition_add_energy(block, energy, "void"));
    CHECK(torchfea_function_Element3DDefinition_add_energy(block, energy, "void") != TORCHFEA_OK);
    torchfea_destroy_ElementEnergyDefinition(energy);
    OK(torchfea_function_Element3DDefinition_get_energy_name(block, 0, &name));
    CHECK(strcmp(name, "void") == 0);
    OK(torchfea_function_Element3DDefinition_get_energy(block, "void", &energy));
    OK(torchfea_function_Element3DDefinition_delete_energy(block, "void"));
    OK(torchfea_function_Element3DDefinition_get_energy_count(block, &count));
    CHECK(count == 0);
    torchfea_destroy_ElementDefinition(block);

    OK(torchfea_function_FSkewPenaltyDefinition_get_penalty_factor(energy, &factor));
    torchfea_destroy_ElementEnergyDefinition(energy);
    OK(torchfea_function_Tensor_copy_to_cpu(factor, &copy, 1));
    CHECK(copy == value);
    torchfea_destroy_Tensor(factor);
    return 0;
}
