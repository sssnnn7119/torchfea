#include "solver/basesolver.h"
#include "model/assembly/reduced_coordinates.h"

namespace torchfea
{
    int BaseSolver::reduced_size(const Assembly &p_assembly)
    {
        return ReducedCoordinates(p_assembly).size();
    }
} // namespace torchfea
