#include "model/loads/moment.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    Moment::Moment(int reference, Tensor moment)
        : ContinuousLoad(std::move(moment)), m_reference(reference)
    {
    }

    std::map<std::string, c10::IValue> Moment::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("reference_index", m_reference);
        return fields;
    }

    void Moment::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(m_reference >= 0 && static_cast<size_t>(m_reference) < p_reference_count,
                          "Unknown load reference point");
    }

    void Moment::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto start = 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * m_reference + 3;
        std::fill_n(p_active.begin() + start, 3, true);
    }

    void Moment::initialize(const AssemblyAnalysis &assembly)
    {
        rp_index = assembly.reference_point_RGC_index(m_reference);
        const auto start = assembly.index_start(rp_index) + 3;
        _indices_force = at::arange(start, start + 3, assembly.reference_nodes().options().dtype(at::kLong));
    }

    std::vector<Tensor> Moment::_get_stiffness(at::TensorList, bool if_onlyforce) const
    {
        if (if_onlyforce)
            return {_indices_force, _parameters};
        return {_indices_force, _parameters, _indices_matrix, _parameters.new_empty({0})};
    }

    Tensor Moment::_get_potential_energy(at::TensorList RGC) const
    {
        return RGC.at(rp_index).narrow(0, 3, 3).dot(_parameters);
    }
} // namespace torchfea
