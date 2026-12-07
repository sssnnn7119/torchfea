#include "model/boundarys/boundary_condition_rp.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    Boundary_Condition_RP::Boundary_Condition_RP(std::string rp_name, std::vector<int64_t> indexDoF)
        : BaseBoundary(std::move(indexDoF), 6), rp_name(std::move(rp_name))
    {
    }

    Boundary_Condition_RP::Boundary_Condition_RP(int64_t p_reference_index, std::vector<int64_t> indexDoF)
        : BaseBoundary(std::move(indexDoF), 6), m_reference_index(p_reference_index)
    {
    }

    void Boundary_Condition_RP::initialize(const Assembly &assembly)
    {
        BaseObj::initialize(assembly);
        const auto reference_point = assembly.get_reference_points()->get(rp_name);
        _constraint_index = reference_point->get_object_field(ObjectMembers::_RGC_index).value();
    }

    void Boundary_Condition_RP::apply(const Assembly &assembly, std::vector<int> &,
                                      std::vector<int> &p_reference_points) const
    {
        const auto &references = assembly.m_reference_points;
        if (m_reference_index)
            p_reference_points.at(*m_reference_index) |= component_mask();
        else
        {
            const auto point = std::ranges::find(references, rp_name, &ReferencePoint::m_name);
            TORCH_CHECK_VALUE(point != references.end(), "Unknown boundary reference point: ", rp_name);
            p_reference_points.at(point - references.begin()) |= component_mask();
        }
    }

    Serializable::Fields Boundary_Condition_RP::_serialize() const
    {
        auto fields = BaseBoundary::_serialize();
        if (m_reference_index)
            fields.emplace("reference_index", *m_reference_index);
        else
            fields.emplace("rp_name", rp_name);
        return fields;
    }
} // namespace torchfea
