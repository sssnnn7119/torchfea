#include "assembly/boundarys/boundary_condition_rp.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = BoundaryDefinition::register_type<
            BoundaryConditionRpDefinition>(); ///< Registers the BoundaryConditionRp definition.
    } // namespace

    void BoundaryConditionRpDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
        p_out.indices(this->m_components);
    }

    std::shared_ptr<const BoundaryDefinition> BoundaryConditionRpDefinition::read_fields(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        const auto components = p_in.indices();
        return std::make_shared<BoundaryConditionRpDefinition>(rp_name, components);
    }

    std::shared_ptr<BaseBoundary> BoundaryConditionRpDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BoundaryConditionRpDefinition>(*this);
        }
        return std::shared_ptr<BoundaryConditionRp>(new BoundaryConditionRp(std::move(definition)));
    }

    void BoundaryConditionRp::build_dofs()
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto &rp = assembly->get_reference_point(def.m_rp_name);
        this->m_output_dofs.clear();
        for (const auto dof : def.m_components)
        {
            TORCH_CHECK(dof >= 0 && static_cast<uint64_t>(dof) < rp.get_num_rgc_dofs(), "Invalid reference component.");
            this->m_output_dofs.push_back(rp.get_rgc_slice().first + dof);
        }
    }

    void BoundaryConditionRp::set_parameters(const ComponentParameters &p_parameters)
    {
        TORCH_CHECK(dynamic_cast<const Parameters *>(&p_parameters), "Expected BoundaryConditionRpParameters.");
    }

    std::shared_ptr<BaseBoundary> BoundaryConditionRp::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<BoundaryConditionRp>(new BoundaryConditionRp(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_output_dofs = this->m_output_dofs;
        return copy;
    }
} // namespace torchfea
