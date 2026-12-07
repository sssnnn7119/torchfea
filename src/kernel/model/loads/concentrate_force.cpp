#include "model/loads/concentrate_force.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    Concentrate_Force::Concentrate_Force(int reference, Tensor force)
        : ContinuousLoad(std::move(force)), m_reference(reference)
    {
    }

    std::map<std::string, c10::IValue> Concentrate_Force::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("reference_index", m_reference);
        return fields;
    }

    void Concentrate_Force::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(m_reference >= 0 && static_cast<size_t>(m_reference) < p_reference_count,
                          "Unknown load reference point");
    }

    void Concentrate_Force::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto start = 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * m_reference + 0;
        std::fill_n(p_active.begin() + start, 3, true);
    }

    void Concentrate_Force::initialize(const AssemblyAnalysis &assembly)
    {
        rp_index = assembly.reference_point_RGC_index(m_reference);
        const auto start = assembly.index_start(rp_index) + 0;
        _indices_force = at::arange(start, start + 3, assembly.reference_nodes().options().dtype(at::kLong));
    }

    std::vector<Tensor> Concentrate_Force::_get_stiffness(at::TensorList, bool if_onlyforce) const
    {
        if (if_onlyforce)
            return {_indices_force, _parameters};
        return {_indices_force, _parameters, _indices_matrix, _parameters.new_empty({0})};
    }

    Tensor Concentrate_Force::_get_potential_energy(at::TensorList RGC) const
    {
        return RGC.at(rp_index).narrow(0, 0, 3).dot(_parameters);
    }
} // namespace torchfea
