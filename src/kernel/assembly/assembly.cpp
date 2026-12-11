#include "assembly/assembly.h"

#include "assembly/assembly_runtime.h"

namespace torchfea
{
    Assembly::Assembly(AssemblyDefinition p_definition, const torch::Device p_device)
        : m_definition(std::move(p_definition)), m_runtime(new AssemblyRuntime(*this, p_device))
    {
    }
    Assembly::~Assembly() = default;

    void Assembly::set_definition(AssemblyDefinition p_definition)
    {
        this->m_definition = std::move(p_definition);
    }
    AssemblyRuntime &Assembly::get_runtime()
    {
        return *this->m_runtime;
    }
    const AssemblyRuntime &Assembly::get_runtime() const
    {
        return *this->m_runtime;
    }
    void Assembly::update()
    {
        this->m_runtime->update();
    }
}  // namespace torchfea
