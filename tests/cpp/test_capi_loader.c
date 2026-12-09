#include "torchfea.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

int main(int p_argc, char **p_argv)
{
    typedef torchfea_status (*Create)(torchfea_handle_fea_controller **);
    typedef torchfea_status (*Destroy)(torchfea_handle_fea_controller *);
    typedef torchfea_status (*SetDtype)(torchfea_dtype);
    torchfea_handle_fea_controller *controller = NULL;
    Create create;
    Destroy destroy;
    SetDtype set_dtype;
    if (p_argc != 2)
    {
        return EXIT_FAILURE;
    }
#ifdef _WIN32
    {
        const HMODULE library = LoadLibraryA(p_argv[1]);
        if (!library)
        {
            fprintf(stderr, "LoadLibrary failed: %lu\n", (unsigned long)GetLastError());
            return EXIT_FAILURE;
        }
        create = (Create)GetProcAddress(library, "torchfea_create_fea_controller");
        destroy = (Destroy)GetProcAddress(library, "torchfea_destroy_fea_controller");
        set_dtype = (SetDtype)GetProcAddress(library, "torchfea_function_Runtime_set_default_dtype");
        if (!create || !destroy || !set_dtype || set_dtype(TORCHFEA_FLOAT64) != TORCHFEA_OK ||
            create(&controller) != TORCHFEA_OK || destroy(controller) != TORCHFEA_OK)
        {
            FreeLibrary(library);
            return EXIT_FAILURE;
        }
        FreeLibrary(library);
    }
#else
    {
        void *library = dlopen(p_argv[1], RTLD_NOW | RTLD_LOCAL);
        void *symbol;
        if (!library)
        {
            fprintf(stderr, "%s\n", dlerror());
            return EXIT_FAILURE;
        }
        /* POSIX guarantees dlsym function pointers; memcpy also keeps strict C99 compilers happy. */
        symbol = dlsym(library, "torchfea_create_fea_controller");
        memcpy(&create, &symbol, sizeof(create));
        symbol = dlsym(library, "torchfea_destroy_fea_controller");
        memcpy(&destroy, &symbol, sizeof(destroy));
        symbol = dlsym(library, "torchfea_function_Runtime_set_default_dtype");
        memcpy(&set_dtype, &symbol, sizeof(set_dtype));
        if (!create || !destroy || !set_dtype || set_dtype(TORCHFEA_FLOAT64) != TORCHFEA_OK ||
            create(&controller) != TORCHFEA_OK || destroy(controller) != TORCHFEA_OK)
        {
            dlclose(library);
            return EXIT_FAILURE;
        }
        dlclose(library);
    }
#endif
    return EXIT_SUCCESS;
}
