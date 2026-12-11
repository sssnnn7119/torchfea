#include "model/assembly.h"

namespace torchfea
{
    Assembly::Assembly(AssemblyDefinition p_definition) : m_definition(std::move(p_definition))
    {
    }
    void Assembly::set_definition(AssemblyDefinition p_definition)
    {
        this->m_definition = std::move(p_definition);
    }
}  // namespace torchfea
