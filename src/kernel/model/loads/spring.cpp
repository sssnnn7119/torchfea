#include "model/loads/spring.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include <algorithm>

namespace torchfea
{
    namespace
    {
        /// Evaluates the material and geometric parts of an axial spring tangent.
        /// @param[in] d Vector from the first endpoint to the second endpoint.
        /// @param[in] k Axial stiffness.
        /// @param[in] L0 Undeformed spring length.
        /// @return Three-by-three Hessian with respect to the segment.
        Tensor _spring_tangent_block(const Tensor &d, const Tensor &k, const Tensor &L0)
        {
            const auto l = d.norm();
            const auto safe_length = at::where(l >= 1e-12, l, at::ones_like(l));
            const auto n = d / safe_length;
            const auto projector = n.outer(n);
            const auto I = at::eye(3, d.options());
            return at::where(l >= 1e-12, k * (projector + (l - L0) / safe_length * (I - projector)),
                             at::zeros_like(I));
        }
    } // namespace

    Spring_RP_RP::Spring_RP_RP(int reference, int second_reference, Tensor parameters)
        : BaseLoad(std::move(parameters)), m_reference(reference), m_second_reference(second_reference)
    {
        TORCH_CHECK_INDEX(second_reference >= 0, "Missing second spring reference point");
    }

    std::map<std::string, c10::IValue> Spring_RP_RP::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("reference_index", m_reference);
        fields.emplace("second_reference_index", m_second_reference);
        return fields;
    }

    void Spring_RP_RP::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(m_reference >= 0 && static_cast<size_t>(m_reference) < p_reference_count,
                          "Unknown spring reference point");
        TORCH_CHECK_INDEX(m_second_reference >= 0 && static_cast<size_t>(m_second_reference) < p_reference_count,
                          "Unknown second spring reference point");
    }

    void Spring_RP_RP::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto prefix = 3 * static_cast<int64_t>(p_part.m_nodes.size());
        std::fill_n(p_active.begin() + prefix + 6LL * m_reference, 3, true);
        std::fill_n(p_active.begin() + prefix + 6LL * m_second_reference, 3, true);
    }

    void Spring_RP_RP::initialize(const AssemblyAnalysis &assembly)
    {
        const auto &reference = assembly.reference_nodes();
        const auto points = assembly.reference_points();
        const auto p1 = at::tensor(at::ArrayRef<double>(points[m_reference].node), at::kDouble).to(reference);
        _rp_index1 = assembly.reference_point_RGC_index(m_reference);
        _rp_index2 = assembly.reference_point_RGC_index(m_second_reference);
        const auto first = assembly.index_start(_rp_index1);
        const auto second = assembly.index_start(_rp_index2);
        _idx_tr1 = at::arange(first, first + 3, reference.options().dtype(at::kLong));
        _idx_tr2 = at::arange(second, second + 3, reference.options().dtype(at::kLong));
        const auto p2 = at::tensor(at::ArrayRef<double>(points[m_second_reference].node), at::kDouble).to(reference);
        m_reference_segment = p2 - p1;
        m_nominal_length = m_reference_segment.norm();
    }

    Tensor Spring_RP_RP::_segment(at::TensorList RGC) const
    {
        return m_reference_segment + RGC.at(_rp_index2).narrow(0, 0, 3) - RGC.at(_rp_index1).narrow(0, 0, 3);
    }

    Tensor Spring_RP_RP::rest_length() const
    {
        const auto L0 = _parameters[1];
        return at::where(L0 < 0., m_nominal_length, L0);
    }

    std::vector<Tensor> Spring_RP_RP::_get_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        const auto d = _segment(RGC);
        const auto l = d.norm();
        const auto safe_length = at::where(l >= 1e-16, l, at::ones_like(l));
        const auto k = _parameters[0];
        const auto L0 = rest_length();
        const auto f = at::where(l >= 1e-16, k * (l - L0) * d / safe_length, at::zeros_like(d));
        const auto F_indices = at::cat({_idx_tr1, _idx_tr2});
        const auto F_values = at::cat({f, -f});
        if (if_onlyforce)
            return {F_indices, F_values};
        const auto K_block = _spring_tangent_block(d, k, L0);
        const auto K_values = at::cat({at::cat({-K_block, K_block}, 1), at::cat({K_block, -K_block}, 1)}, 0);
        const auto count = F_indices.numel();
        const auto K_indices = at::stack({F_indices.repeat_interleave(count), F_indices.repeat({count})});
        return {F_indices, F_values, K_indices, K_values.flatten()};
    }

    Tensor Spring_RP_RP::_get_potential_energy(at::TensorList RGC) const
    {
        const auto extension = _segment(RGC).norm() - rest_length();
        return -0.5 * _parameters[0] * extension.square();
    }

    Spring_RP_Point::Spring_RP_Point(int reference, Tensor parameters)
        : BaseLoad(std::move(parameters)), m_reference(reference)
    {
    }

    std::map<std::string, c10::IValue> Spring_RP_Point::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("reference_index", m_reference);
        return fields;
    }

    void Spring_RP_Point::validate_target(const PlacedMesh &, size_t p_reference_count) const
    {
        TORCH_CHECK_INDEX(m_reference >= 0 && static_cast<size_t>(m_reference) < p_reference_count,
                          "Unknown spring reference point");
    }

    void Spring_RP_Point::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        const auto prefix = 3 * static_cast<int64_t>(p_part.m_nodes.size());
        std::fill_n(p_active.begin() + prefix + 6LL * m_reference, 3, true);
    }

    void Spring_RP_Point::initialize(const AssemblyAnalysis &assembly)
    {
        const auto &reference = assembly.reference_nodes();
        const auto points = assembly.reference_points();
        const auto p1 = at::tensor(at::ArrayRef<double>(points[m_reference].node), at::kDouble).to(reference);
        _rp_index = assembly.reference_point_RGC_index(m_reference);
        const auto first = assembly.index_start(_rp_index);
        _idx_tr = at::arange(first, first + 3, reference.options().dtype(at::kLong));
        m_reference_segment = -p1;
        m_nominal_length = (_parameters.narrow(0, 2, 3).to(p1) - p1).norm();
    }

    Tensor Spring_RP_Point::_segment(at::TensorList RGC) const
    {
        return m_reference_segment + _parameters.narrow(0, 2, 3) - RGC.at(_rp_index).narrow(0, 0, 3);
    }

    Tensor Spring_RP_Point::rest_length() const
    {
        const auto L0 = _parameters[1];
        return at::where(L0 < 0., m_nominal_length, L0);
    }

    std::vector<Tensor> Spring_RP_Point::_get_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        const auto d = _segment(RGC);
        const auto l = d.norm();
        const auto safe_length = at::where(l >= 1e-16, l, at::ones_like(l));
        const auto k = _parameters[0];
        const auto L0 = rest_length();
        const auto f = at::where(l >= 1e-16, k * (l - L0) * d / safe_length, at::zeros_like(d));
        const auto F_indices = _idx_tr;
        const auto F_values = f;
        if (if_onlyforce)
            return {F_indices, F_values};
        const auto K_block = _spring_tangent_block(d, k, L0);
        const auto K_values = -K_block;
        const auto count = F_indices.numel();
        const auto K_indices = at::stack({F_indices.repeat_interleave(count), F_indices.repeat({count})});
        return {F_indices, F_values, K_indices, K_values.flatten()};
    }

    Tensor Spring_RP_Point::_get_potential_energy(at::TensorList RGC) const
    {
        const auto extension = _segment(RGC).norm() - rest_length();
        return -0.5 * _parameters[0] * extension.square();
    }
} // namespace torchfea
