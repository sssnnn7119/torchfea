#include "model/assembler.h"
namespace torchfea
{
    Assembly::Assembly(AssemblyDefinition p_definition) : m_definition(std::move(p_definition))
    {
    }
    void Assembly::set_definition(AssemblyDefinition p_definition)
    {
        this->m_definition = std::move(p_definition);
    }
    std::shared_ptr<Assembler> Assembly::build_assembler(std::map<std::string, std::shared_ptr<Part>> p_parts,
                                                         const torch::Device p_device) const
    {
        auto assembler =
            std::shared_ptr<Assembler>(new Assembler(this->shared_from_this(), std::move(p_parts), p_device));
        assembler->_build();
        return assembler;
    }
}  // namespace torchfea
