#pragma once
#include "model/instance.h"
#include "model/reference_point.h"
#include "model/constraints/base.h"
#include "model/loads/base.h"
#include "model/boundarys/boundary_condition.h"

namespace torchfea
{
    /// Persistent definitions of one finite element problem.
    struct AssemblyDefinition
    {
        std::map<std::string, std::pair<InstanceDefinition, InstanceParameters>>
            m_instances;  ///< Named placements.
        std::map<std::string, std::shared_ptr<const LoadDefinition>>
            m_loads;                                                         ///< Load factories and targets.
        std::map<std::string, ReferencePointParameters> m_reference_points;  ///< Named reference positions.
        std::map<std::string, std::shared_ptr<const ConstraintDefinition>>
            m_constraints;  ///< Kinematic relations.
        std::map<std::string, std::shared_ptr<const BoundaryDefinition>>
            m_boundaries;  ///< Prescribed components and their targets.
    };
    /// Owns problem definitions and constructs independent computation runtimes.
    class Assembly final : public std::enable_shared_from_this<Assembly>
    {
    public:
        /// @param[in] p_definition Named components of the model.
        explicit Assembly(AssemblyDefinition p_definition);
        /// @return Current assembly definition.
        const AssemblyDefinition &get_definition() const
        {
            return this->m_definition;
        }
        /// @param[in] p_definition Definition to use at the next runtime update.
        void set_definition(AssemblyDefinition p_definition);
        /// @param[in] p_parts Named meshes shared with the model owner.
        /// @param[in] p_device Device for assembled coordinates and forces.
        /// @return Independently initialized runtime retaining this assembly and its parts.
        std::shared_ptr<Assembler> build_assembler(std::map<std::string, std::shared_ptr<Part>> p_parts,
                                                   torch::Device p_device = torch::kCPU) const;

    private:
        AssemblyDefinition m_definition;  ///< Persistent problem definition.
    };
}  // namespace torchfea
