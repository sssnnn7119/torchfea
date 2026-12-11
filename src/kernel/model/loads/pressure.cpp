#include "model/loads/pressure.h"
#include "model/assembler.h"

#include <cstdint>
#include <vector>

namespace torchfea
{
    namespace
    {
        /// Forms the skew matrix of each input vector.
        ///
        /// @param[in] p_v Floating vectors [face,3].
        /// @return Skew matrices [face,3,3].
        torch::Tensor skew(const torch::Tensor &p_v)
        {
            const auto x = p_v.select(1, 0);
            const auto y = p_v.select(1, 1);
            const auto z = p_v.select(1, 2);
            const auto zero = torch::zeros_like(x);
            return torch::stack({zero, -z, y, z, zero, -x, -y, x, zero}, 1).reshape({-1, 3, 3});
        }
        /// Evaluates the oriented-volume gradient with respect to triangle vertices.
        ///
        /// @param[in] p_x Current triangle coordinates [face,3,3].
        /// @return Coordinate gradients [face,3,3].
        torch::Tensor volume_gradient(const torch::Tensor &p_x)
        {
            return torch::cross(p_x.roll({-1}, {1}), p_x.roll({-2}, {1}), 2) / 6.;
        }
    }  // namespace
    std::unique_ptr<BaseLoad> PressureDefinition::build() const
    {
        return std::make_unique<Pressure>(*this, PressureParameters{});
    }
    void Pressure::update(const Assembler &p_assembler)
    {
        const auto &def = this->get_definition();
        const auto &ins = p_assembler.get_instance(def.m_instance_name);
        const auto &surface = p_assembler.get_part(ins.get_definition().m_part_name)
                                  .get_definition()
                                  .m_surfaces.at(def.m_surface_name);
        std::vector<int64_t> connectivity;
        connectivity.reserve(surface.size() * 3);
        for (const auto &face : surface)
        {
            connectivity.insert(connectivity.end(), face.begin(), face.end());
        }
        const auto faces =
            torch::tensor(connectivity,
                          torch::TensorOptions().dtype(torch::kLong).device(p_assembler.get_device()))
                .reshape({static_cast<int64_t>(surface.size()), 3});
        const auto indices = faces.unsqueeze(-1) * 3 + torch::arange(3, faces.options()) +
                             p_assembler.get_rgc_slice(def.m_instance_name).first;
        this->_get_runtime() = {
            ins.get_nodes().index_select(0, faces.flatten()).reshape({faces.size(0), 3, 3}),
            ForceAndTangent::coo_indices(indices.flatten(1)), indices};
    }
    void Pressure::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->_get_runtime().m_indices.flatten(), true);
    }
    torch::Tensor Pressure::_positions(const torch::Tensor &p_rgc) const
    {
        TORCH_CHECK(this->_get_parameters().m_pressure.defined(),
                    "Apply the pressure work condition before assembly.");
        return this->_get_runtime().m_nodes + p_rgc.index({this->_get_runtime().m_indices});
    }
    torch::Tensor Pressure::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto x = this->_positions(p_rgc);
        return -this->_get_parameters().m_pressure.to(p_rgc) *
               (x.select(1, 0) * torch::cross(x.select(1, 1), x.select(1, 2), 1)).sum() / 6.;
    }
    ForceContribution Pressure::get_force(const torch::Tensor &p_rgc) const
    {
        return {this->_get_runtime().m_indices.flatten(),
                -this->_get_parameters().m_pressure.to(p_rgc) *
                    volume_gradient(this->_positions(p_rgc)).flatten()};
    }
    ForceAndTangent Pressure::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        const auto x = this->_positions(p_rgc);
        const auto a = skew(x.select(1, 0));
        const auto b = skew(x.select(1, 1));
        const auto c = skew(x.select(1, 2));
        const auto zero = torch::zeros_like(a);
        const auto hessian = torch::cat(
            {torch::cat({zero, -c, b}, 2), torch::cat({c, zero, -a}, 2), torch::cat({-b, a, zero}, 2)}, 1);
        const auto dofs = this->_get_runtime().m_indices.flatten(1);
        const auto pressure = this->_get_parameters().m_pressure.to(p_rgc);
        return {{dofs.flatten(), -pressure * volume_gradient(x).flatten()},
                this->_get_runtime().m_tangent_indices,
                -pressure * hessian.flatten() / 6.};
    }
    std::shared_ptr<const LoadParameters> Pressure::interpolate_parameters(const LoadParameters *p_start,
                                                                           const LoadParameters &p_target,
                                                                           const double p_alpha) const
    {
        const auto *target = dynamic_cast<const PressureParameters *>(&p_target);
        const auto *start = dynamic_cast<const PressureParameters *>(p_start);
        TORCH_CHECK(target && (!p_start || start), "Pressure requires PressureParameters.");
        /// Validates and views one pressure magnitude as a scalar tensor.
        ///
        /// @param[in] p_values Pressure record with one floating magnitude.
        /// @return Scalar view retaining the pressure input graph.
        const auto scalar = [](const PressureParameters &p_values)
        {
            TORCH_CHECK(p_values.m_pressure.defined() && p_values.m_pressure.is_floating_point() &&
                            p_values.m_pressure.numel() == 1,
                        "Expected one floating pressure magnitude.");
            return p_values.m_pressure.reshape({});
        };
        const auto end = scalar(*target);
        const auto begin = start ? scalar(*start).to(end) : torch::zeros_like(end);
        return std::make_shared<PressureParameters>(p_alpha == 1. ? end : torch::lerp(begin, end, p_alpha));
    }
}  // namespace torchfea
