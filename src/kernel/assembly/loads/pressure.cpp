#include "assembly/loads/pressure.h"
#include "assembly/assembly_runtime.h"

#include <cstdint>
#include <vector>

namespace torchfea
{
    namespace
    {
        /// Copies one pressure input into scalar calculation storage on the reference device.
        ///
        /// @param[in] p_pressure Floating pressure tensor containing one value.
        /// @param[in] p_reference Prepared placement tensor supplying the calculation dtype and device.
        /// @return Independent scalar pressure retaining its source autograd graph.
        torch::Tensor copy_pressure(const torch::Tensor &p_pressure, const torch::Tensor &p_reference)
        {
            const at::AutoGradMode guard(true);
            TORCH_CHECK(p_pressure.defined() && p_pressure.is_floating_point() && p_pressure.numel() == 1,
                        "Expected one floating pressure magnitude.");
            TORCH_CHECK(p_reference.defined(), "Prepare pressure geometry before applying work conditions.");
            return p_pressure.to(p_reference).clone().reshape({});
        }

        /// Forms the skew matrix of each input vector.
        ///
        /// @param[in] p_v Floating vectors [batch,3].
        /// @return Skew matrices [batch,3,3].
        torch::Tensor skew(const torch::Tensor &p_v)
        {
            const auto x = p_v.select(1, 0);
            const auto y = p_v.select(1, 1);
            const auto z = p_v.select(1, 2);
            const auto zero = torch::zeros_like(x);
            return torch::stack({zero, -z, y, z, zero, -x, -y, x, zero}, 1).reshape({-1, 3, 3});
        }
    }  // namespace
    std::unique_ptr<BaseLoad> PressureDefinition::build() const
    {
        return std::make_unique<Pressure>(*this, PressureParameters{});
    }
    std::vector<std::shared_ptr<const BaseSurface>> Pressure::get_surfaces() const
    {
        return this->_get_runtime().m_surfaces;
    }
    void Pressure::update(const AssemblyRuntime &p_runtime)
    {
        const at::AutoGradMode guard(true);
        const auto &definition = this->get_definition();
        const auto &instance = p_runtime.get_instance(definition.m_instance_name);
        const auto rotation = instance.get_rotation_matrix();
        const auto &parameters = this->_get_parameters();
        this->_get_runtime() = {
            instance.get_part_runtime()->m_surfaces.at(definition.m_surface_name), rotation,
            instance.get_translation(), p_runtime.get_rgc_slice(definition.m_instance_name).first,
            parameters.m_pressure.defined() ? copy_pressure(parameters.m_pressure, rotation)
                                            : torch::Tensor{}};
    }
    void Pressure::update(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const PressureParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Pressure requires PressureParameters.");
        auto &runtime = this->_get_runtime();
        runtime.m_pressure = copy_pressure(parameters->m_pressure, runtime.m_rotation_matrix);
    }
    void Pressure::set_required_DoFs(torch::Tensor &p_mask) const
    {
        for (const auto &surface : this->_get_runtime().m_surfaces)
        {
            p_mask.index_fill_(0,
                               surface->get_runtime().m_indices.to(p_mask.device()).flatten() +
                                   this->_get_runtime().m_offset,
                               true);
        }
    }
    torch::Tensor Pressure::_positions(const SurfaceRuntime &p_surface, const torch::Tensor &p_rgc) const
    {
        TORCH_CHECK(this->_get_runtime().m_pressure.defined(),
                    "Apply the pressure work condition before assembly.");
        const auto &runtime = this->_get_runtime();
        const auto reference =
            p_surface.m_nodes.to(p_rgc).matmul(runtime.m_rotation_matrix.t()) + runtime.m_translation;
        return reference + p_rgc.index({p_surface.m_indices.to(p_rgc.device()) + runtime.m_offset});
    }
    torch::Tensor Pressure::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        auto volume = torch::zeros({}, p_rgc.options());
        for (const auto &block : this->_get_runtime().m_surfaces)
        {
            const auto &surface = block->get_runtime();
            const auto shape = surface.m_shape.to(p_rgc);
            const auto weights = surface.m_weights.to(p_rgc);
            const auto frame = torch::einsum("qka,fai->qfki", {shape, this->_positions(surface, p_rgc)});
            const auto determinant =
                (frame.select(2, 0) * torch::cross(frame.select(2, 1), frame.select(2, 2), 2)).sum(2);
            volume = volume + (weights.unsqueeze(1) * determinant).sum() / 3.;
        }
        return -this->_get_runtime().m_pressure.to(p_rgc) * volume;
    }
    ForceContribution Pressure::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }
    ForceAndTangent Pressure::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }
    ForceAndTangent Pressure::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> tangent_indices;
        std::vector<torch::Tensor> tangents;
        TORCH_CHECK(this->_get_runtime().m_pressure.defined(),
                    "Apply the pressure work condition before assembly.");
        const auto pressure = this->_get_runtime().m_pressure.to(p_rgc);
        for (const auto &block : this->_get_runtime().m_surfaces)
        {
            const auto &surface = block->get_runtime();
            const auto shape = surface.m_shape.to(p_rgc);
            const auto weights = surface.m_weights.to(p_rgc);
            const auto frame = torch::einsum("qka,fai->qfki", {shape, this->_positions(surface, p_rgc)});
            const auto cofactors = torch::cross(frame.roll({-1}, {2}), frame.roll({-2}, {2}), 3);
            indices.push_back(surface.m_indices.to(p_rgc.device()).flatten() + this->_get_runtime().m_offset);
            forces.push_back(-pressure / 3. *
                             torch::einsum("qka,qfki,q->fai", {shape, cofactors, weights}).flatten());
            if (p_tangent)
            {
                const auto columns = frame.reshape({-1, 3, 3});
                const auto a = skew(columns.select(1, 0));
                const auto b = skew(columns.select(1, 1));
                const auto c = skew(columns.select(1, 2));
                const auto zero = torch::zeros_like(a);
                const auto hessian = torch::cat({torch::cat({zero, -c, b}, 2), torch::cat({c, zero, -a}, 2),
                                                 torch::cat({-b, a, zero}, 2)},
                                                1)
                                         .reshape({frame.size(0), frame.size(1), 3, 3, 3, 3});
                tangent_indices.push_back(surface.m_tangent_indices.to(p_rgc.device()) +
                                          this->_get_runtime().m_offset);
                tangents.push_back(
                    -pressure / 3. *
                    torch::einsum("qka,qfkilj,qlb,q->faibj", {shape, hessian, shape, weights}).flatten());
            }
        }
        return {{torch::cat(indices), torch::cat(forces)},
                p_tangent ? torch::cat(tangent_indices, 1) : torch::empty({2, 0}, indices.front().options()),
                p_tangent ? torch::cat(tangents) : p_rgc.slice(0, 0, 0)};
    }
    std::shared_ptr<const LoadParameters> Pressure::interpolate_parameters(const LoadParameters *p_start,
                                                                           const LoadParameters &p_target,
                                                                           const double p_alpha) const
    {
        const at::AutoGradMode guard(true);
        const auto *target = dynamic_cast<const PressureParameters *>(&p_target);
        const auto *start = dynamic_cast<const PressureParameters *>(p_start);
        TORCH_CHECK(target && (!p_start || start), "Pressure requires PressureParameters.");
        /// Validates and copies one pressure magnitude into a scalar tensor.
        ///
        /// @param[in] p_values Pressure record with one floating magnitude.
        /// @return Independent scalar copy retaining the pressure input graph.
        const auto scalar = [](const PressureParameters &p_values)
        {
            TORCH_CHECK(p_values.m_pressure.defined() && p_values.m_pressure.is_floating_point() &&
                            p_values.m_pressure.numel() == 1,
                        "Expected one floating pressure magnitude.");
            return p_values.m_pressure.clone().reshape({});
        };
        const auto end = scalar(*target);
        const auto begin = start ? scalar(*start).to(end) : torch::zeros_like(end);
        return std::make_shared<PressureParameters>(p_alpha == 1. ? end : torch::lerp(begin, end, p_alpha));
    }
}  // namespace torchfea
