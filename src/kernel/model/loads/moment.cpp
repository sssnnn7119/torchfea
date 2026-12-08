#include "model/loads/moment.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    Moment::Moment(int p_reference, Tensor p_moment)
        : ContinuousLoad(std::move(p_moment)), m_reference(p_reference)
    {
    }

    Serializable::Fields Moment::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("reference_index", this->m_reference);
        return fields;
    }

    void Moment::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(this->m_reference >= 0 && static_cast<size_t>(this->m_reference) < p_reference_count,
                          "Unknown load reference point");
    }

    void Moment::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto start = 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * this->m_reference + 3;
        std::fill_n(p_active.begin() + start, 3, true);
    }

    void Moment::initialize(const Assembly &p_assembly)
    {
        this->m_rp_index = p_assembly.reference_point_RGC_index(this->m_reference);
        const auto start = p_assembly.index_start(this->m_rp_index) + 3;
        this->m_indices_force = at::arange(start, start + 3, p_assembly.reference_nodes().options().dtype(at::kLong));
    }

    std::vector<Tensor> Moment::_get_stiffness(at::TensorList, bool p_if_onlyforce) const
    {
        if (p_if_onlyforce)
            return {this->m_indices_force, this->m_parameters};
        return {this->m_indices_force, this->m_parameters, this->m_indices_matrix, this->m_parameters.new_empty({0})};
    }

    Tensor Moment::_get_potential_energy(at::TensorList p_RGC) const
    {
        return p_RGC.at(this->m_rp_index).narrow(0, 3, 3).dot(this->m_parameters);
    }
} // namespace torchfea
