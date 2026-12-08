#include "model/loads/spring.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    namespace
    {
        /// Evaluates the material and geometric parts of an axial spring tangent.
        /// @param[in] p_d Vector from the first endpoint to the second endpoint.
        /// @param[in] p_k Axial stiffness.
        /// @param[in] p_L0 Undeformed spring length.
        /// @return Three-by-three Hessian with respect to the segment.
        Tensor _spring_tangent_block(const Tensor &p_d, const Tensor &p_k, const Tensor &p_L0)
        {
            const auto l = p_d.norm();
            const auto safe_length = at::where(l >= 1e-12, l, at::ones_like(l));
            const auto n = p_d / safe_length;
            const auto projector = n.outer(n);
            const auto I = at::eye(3, p_d.options());
            return at::where(l >= 1e-12, p_k * (projector + (l - p_L0) / safe_length * (I - projector)),
                             at::zeros_like(I));
        }
    } // namespace

    Spring_RP_RP::Spring_RP_RP(int p_reference, int p_second_reference, Tensor p_parameters)
        : BaseLoad(std::move(p_parameters)), m_reference(p_reference), m_second_reference(p_second_reference)
    {
        TORCH_CHECK_INDEX(p_second_reference >= 0, "Missing second spring reference point");
    }

    void Spring_RP_RP::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(this->m_reference >= 0 && static_cast<size_t>(this->m_reference) < p_reference_count,
                          "Unknown spring reference point");
        TORCH_CHECK_INDEX(this->m_second_reference >= 0 && static_cast<size_t>(this->m_second_reference) < p_reference_count,
                          "Unknown second spring reference point");
    }

    void Spring_RP_RP::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto prefix = 3 * static_cast<int64_t>(p_part.m_nodes.size());
        std::fill_n(p_active.begin() + prefix + 6LL * this->m_reference, 3, true);
        std::fill_n(p_active.begin() + prefix + 6LL * this->m_second_reference, 3, true);
    }

    void Spring_RP_RP::initialize(const Assembly &p_assembly)
    {
        const auto &reference = p_assembly.reference_nodes();
        const auto points = p_assembly.reference_points();
        const auto p1 = points[this->m_reference].m_node.to(reference);
        this->m_rp_index1 = p_assembly.reference_point_RGC_index(this->m_reference);
        this->m_rp_index2 = p_assembly.reference_point_RGC_index(this->m_second_reference);
        const auto first = p_assembly.index_start(this->m_rp_index1);
        const auto second = p_assembly.index_start(this->m_rp_index2);
        this->m_idx_tr1 = at::arange(first, first + 3, reference.options().dtype(at::kLong));
        this->m_idx_tr2 = at::arange(second, second + 3, reference.options().dtype(at::kLong));
        const auto p2 = points[this->m_second_reference].m_node.to(reference);
        this->m_reference_segment = p2 - p1;
        this->m_nominal_length = this->m_reference_segment.norm();
    }

    Serializable::Fields Spring_RP_RP::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("reference_index", this->m_reference);
        fields.emplace("second_reference_index", this->m_second_reference);
        return fields;
    }

    Tensor Spring_RP_RP::_segment(at::TensorList p_RGC) const
    {
        return this->m_reference_segment + p_RGC.at(this->m_rp_index2).narrow(0, 0, 3) - p_RGC.at(this->m_rp_index1).narrow(0, 0, 3);
    }

    Tensor Spring_RP_RP::rest_length() const
    {
        const auto L0 = this->m_parameters[1];
        return at::where(L0 < 0., this->m_nominal_length, L0);
    }

    std::vector<Tensor> Spring_RP_RP::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto d = this->_segment(p_RGC);
        const auto l = d.norm();
        const auto safe_length = at::where(l >= 1e-16, l, at::ones_like(l));
        const auto k = this->m_parameters[0];
        const auto L0 = this->rest_length();
        const auto f = at::where(l >= 1e-16, k * (l - L0) * d / safe_length, at::zeros_like(d));
        const auto F_indices = at::cat({this->m_idx_tr1, this->m_idx_tr2});
        const auto F_values = at::cat({f, -f});
        if (p_if_onlyforce)
            return {F_indices, F_values};
        const auto K_block = _spring_tangent_block(d, k, L0);
        const auto K_values = at::cat({at::cat({-K_block, K_block}, 1), at::cat({K_block, -K_block}, 1)}, 0);
        const auto count = F_indices.numel();
        const auto K_indices = at::stack({F_indices.repeat_interleave(count), F_indices.repeat({count})});
        return {F_indices, F_values, K_indices, K_values.flatten()};
    }

    Tensor Spring_RP_RP::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto extension = this->_segment(p_RGC).norm() - this->rest_length();
        return -0.5 * this->m_parameters[0] * extension.square();
    }

    Spring_RP_Point::Spring_RP_Point(int p_reference, Tensor p_parameters)
        : BaseLoad(std::move(p_parameters)), m_reference(p_reference)
    {
    }

    void Spring_RP_Point::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(this->m_reference >= 0 && static_cast<size_t>(this->m_reference) < p_reference_count,
                          "Unknown spring reference point");
    }

    void Spring_RP_Point::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto prefix = 3 * static_cast<int64_t>(p_part.m_nodes.size());
        std::fill_n(p_active.begin() + prefix + 6LL * this->m_reference, 3, true);
    }

    void Spring_RP_Point::initialize(const Assembly &p_assembly)
    {
        const auto &reference = p_assembly.reference_nodes();
        const auto points = p_assembly.reference_points();
        const auto p1 = points[this->m_reference].m_node.to(reference);
        this->m_rp_index = p_assembly.reference_point_RGC_index(this->m_reference);
        const auto first = p_assembly.index_start(this->m_rp_index);
        this->m_idx_tr = at::arange(first, first + 3, reference.options().dtype(at::kLong));
        this->m_reference_segment = -p1;
        this->m_nominal_length = (this->m_parameters.narrow(0, 2, 3).to(p1) - p1).norm();
    }

    Serializable::Fields Spring_RP_Point::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("reference_index", this->m_reference);
        return fields;
    }

    Tensor Spring_RP_Point::_segment(at::TensorList p_RGC) const
    {
        return this->m_reference_segment + this->m_parameters.narrow(0, 2, 3) - p_RGC.at(this->m_rp_index).narrow(0, 0, 3);
    }

    Tensor Spring_RP_Point::rest_length() const
    {
        const auto L0 = this->m_parameters[1];
        return at::where(L0 < 0., this->m_nominal_length, L0);
    }

    std::vector<Tensor> Spring_RP_Point::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto d = this->_segment(p_RGC);
        const auto l = d.norm();
        const auto safe_length = at::where(l >= 1e-16, l, at::ones_like(l));
        const auto k = this->m_parameters[0];
        const auto L0 = this->rest_length();
        const auto f = at::where(l >= 1e-16, k * (l - L0) * d / safe_length, at::zeros_like(d));
        const auto F_indices = this->m_idx_tr;
        const auto F_values = f;
        if (p_if_onlyforce)
            return {F_indices, F_values};
        const auto K_block = _spring_tangent_block(d, k, L0);
        const auto K_values = -K_block;
        const auto count = F_indices.numel();
        const auto K_indices = at::stack({F_indices.repeat_interleave(count), F_indices.repeat({count})});
        return {F_indices, F_values, K_indices, K_values.flatten()};
    }

    Tensor Spring_RP_Point::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto extension = this->_segment(p_RGC).norm() - this->rest_length();
        return -0.5 * this->m_parameters[0] * extension.square();
    }
} // namespace torchfea
