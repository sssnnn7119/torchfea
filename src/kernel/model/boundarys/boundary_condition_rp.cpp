#include "model/boundarys/boundary_condition_rp.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    Boundary_Condition_RP::Boundary_Condition_RP(std::string p_rp_name, std::vector<int64_t> p_indexDoF)
        : BaseBoundary(std::move(p_indexDoF), 6), m_rp_name(std::move(p_rp_name))
    {
    }

    Boundary_Condition_RP::Boundary_Condition_RP(int64_t p_reference_index, std::vector<int64_t> p_indexDoF)
        : BaseBoundary(std::move(p_indexDoF), 6), m_reference_index(p_reference_index)
    {
    }

    void Boundary_Condition_RP::initialize(const Assembly &p_assembly)
    {
        if (p_assembly.get_reference_points()->contains(this->m_rp_name))
        {
            if (this->m_RGC_index)
                this->BaseObj::initialize(p_assembly);
            this->m_constraint_index = p_assembly.get_reference_points()->get(this->m_rp_name)
                                          ->get_object_field(ObjectMembers::m_RGC_index).value();
        }
        else
        {
            const auto references = p_assembly.reference_points();
            const auto point = std::ranges::find(references, this->m_rp_name, &ReferencePoint::m_name);
            TORCH_CHECK_VALUE(this->m_reference_index || point != references.end(), "Unknown boundary reference point");
            this->m_constraint_index = p_assembly.reference_point_RGC_index(
                this->m_reference_index.value_or(point - references.begin()));
        }
    }

    void Boundary_Condition_RP::apply(const Assembly &p_assembly, std::vector<int> &,
                                      std::vector<int> &p_reference_points) const
    {
        const auto &references = p_assembly.m_placed_reference_points;
        if (this->m_reference_index)
            p_reference_points.at(*this->m_reference_index) |= this->component_mask();
        else
        {
            const auto point = std::ranges::find(references, this->m_rp_name, &ReferencePoint::m_name);
            TORCH_CHECK_VALUE(point != references.end(), "Unknown boundary reference point: ", this->m_rp_name);
            p_reference_points.at(point - references.begin()) |= this->component_mask();
        }
    }

    Serializable::Fields Boundary_Condition_RP::_serialize() const
    {
        auto fields = this->BaseBoundary::_serialize();
        if (this->m_reference_index)
            fields.emplace("reference_index", *this->m_reference_index);
        else
            fields.emplace("rp_name", this->m_rp_name);
        return fields;
    }
} // namespace torchfea
