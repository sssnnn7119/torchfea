#include "assembly/loads/pressure.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace torchfea
{
    void PressureParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_pressure);
    }

    std::shared_ptr<const LoadParameters> PressureParameters::deserialize(archive::Reader &p_in)
    {
        const auto pressure = p_in.tensor();
        return std::make_shared<PressureParameters>(pressure);
    }

    namespace
    {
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

    void PressureDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_surface_name);
    }

    std::shared_ptr<const LoadDefinition> PressureDefinition::deserialize(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto surface_name = p_in.text();
        return std::make_shared<PressureDefinition>(instance_name, surface_name);
    }

    std::shared_ptr<BaseLoad> PressureDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PressureDefinition>(*this);
        }
        return std::shared_ptr<Pressure>(new Pressure(std::move(definition)));
    }

    void PressureRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        assembly->get_instance(def.m_instance_name).set_surface_dofs(def.m_surface_name, p_mask);
    }

    void PressureRuntime::initialize()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto parameters = std::move(this->m_parameters);
        const auto &instance = assembly->get_instance(this->m_load_def->m_instance_name);
        const auto rotation = instance.get_rotation_matrix();
        const auto part = instance.get_part_runtime();
        const auto surfaces = part->get_surfaces(this->m_load_def->m_surface_name);
        this->m_surfaces_runtime.assign(surfaces.begin(), surfaces.end());
        this->m_rotation_matrix = rotation;
        this->m_translation = instance.get_translation();
        this->m_offset = instance.get_rgc_slice().first;

        // A single pressure can span triangles and quadrilaterals sharing the same edges.
        std::vector<torch::Tensor> connectivity;
        std::vector<torch::Tensor> nodes;
        for (const auto &surface : surfaces)
        {
            connectivity.push_back(surface->m_connectivity);
            nodes.push_back(surface->m_connectivity.flatten());
        }
        std::tie(this->m_tangent_indices, this->m_index_matrix_coalesce) =
            ForceAndTangent::coo_indices(connectivity, part->m_nodes.size(0), this->m_offset);
        const auto [loaded, inverse, counts] = torch::_unique2(torch::cat(nodes), true, true, false);
        this->m_force_indices =
            (loaded.unsqueeze(1) * 3 + torch::arange(3, loaded.options()) + this->m_offset).flatten();
        this->m_index_force_coalesce = inverse;
        if (parameters.m_pressure.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    std::vector<std::shared_ptr<const BaseSurfaceRuntime>> PressureRuntime::get_surfaces() const
    {
        std::vector<std::shared_ptr<const BaseSurfaceRuntime>> surfaces;
        surfaces.reserve(this->m_surfaces_runtime.size());
        for (const auto &link : this->m_surfaces_runtime)
        {
            auto surface = link.lock();
            TORCH_CHECK(surface, "The pressure surface runtime has expired.");
            surfaces.push_back(std::move(surface));
        }
        return surfaces;
    }

    void PressureRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const PressureParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PressureParameters.");
        this->m_parameter_values = this->_field(parameters->m_pressure, 1).clone();
    }

    torch::Tensor PressureRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        auto volume = torch::zeros({}, p_rgc.options());
        for (const auto &link : this->m_surfaces_runtime)
        {
            const auto block = link.lock();
            TORCH_CHECK(block, "The pressure surface runtime has expired.");
            const auto &surface = *block;
            const auto shape = surface.m_shape.to(p_rgc);
            const auto weights = surface.m_weights.to(p_rgc);
            const auto frame = torch::einsum("qka,fai->qfki", {shape, this->_positions(surface, p_rgc)});
            const auto determinant =
                (frame.select(2, 0) * torch::cross(frame.select(2, 1), frame.select(2, 2), 2)).sum(2);
            volume = volume + (weights.unsqueeze(1) * determinant).sum() / 3.;
        }
        return -this->m_parameter_values[0].to(p_rgc) * volume;
    }

    ForceContribution PressureRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent PressureRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    std::shared_ptr<const LoadParameters>
    PressureRuntime::interpolate_parameters(const LoadParameters *p_start, const LoadParameters &p_target,
                                            const double p_alpha) const
    {
        const auto *target = dynamic_cast<const PressureParameters *>(&p_target);
        const auto *start = dynamic_cast<const PressureParameters *>(p_start);
        TORCH_CHECK(target && (!p_start || start), "Expected PressureParameters.");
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

    torch::Tensor PressureRuntime::_positions(const BaseSurfaceRuntime &p_surface,
                                              const torch::Tensor &p_rgc) const
    {
        TORCH_CHECK(this->m_parameter_values.defined(), "Apply the pressure work condition before assembly.");
        const auto reference =
            p_surface.m_nodes.to(p_rgc).matmul(this->m_rotation_matrix.t()) + this->m_translation;
        return reference + p_rgc.index({p_surface.m_indices.to(p_rgc.device()) + this->m_offset});
    }

    ForceAndTangent PressureRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> tangents;
        TORCH_CHECK(this->m_parameter_values.defined(), "Apply the pressure work condition before assembly.");
        const auto pressure = this->m_parameter_values[0].to(p_rgc);
        for (const auto &link : this->m_surfaces_runtime)
        {
            const auto block = link.lock();
            TORCH_CHECK(block, "The pressure surface runtime has expired.");
            const auto &surface = *block;
            const auto shape = surface.m_shape.to(p_rgc);
            const auto weights = surface.m_weights.to(p_rgc);
            const auto frame = torch::einsum("qka,fai->qfki", {shape, this->_positions(surface, p_rgc)});
            const auto cofactors = torch::cross(frame.roll({-1}, {2}), frame.roll({-2}, {2}), 3);
            forces.push_back(torch::einsum("qka,qfki,q->fai", {shape, cofactors, weights}).reshape({-1, 3}));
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
                tangents.push_back(
                    torch::einsum("qka,qfkilj,qlb,q->fabij", {shape, hessian, shape, weights}).reshape({-1, 9}));
            }
        }

        const auto force = p_rgc.new_zeros({this->m_force_indices.numel() / 3, 3})
                               .index_add_(0, this->m_index_force_coalesce, torch::cat(forces));
        const ForceContribution response{this->m_force_indices, -pressure / 3. * force.flatten()};
        if (!p_tangent)
        {
            return {response, {}, {}};
        }
        const auto values = p_rgc.new_zeros({this->m_tangent_indices.size(1) / 9, 9})
                                .index_add_(0, this->m_index_matrix_coalesce, torch::cat(tangents));
        return {response, this->m_tangent_indices, -pressure / 3. * values.flatten()};
    }

    void Pressure::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PressureParameters.");
        this->m_parameters = parameters->clone();
    }

    PressureRuntime &Pressure::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const PressureRuntime &Pressure::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const PressureRuntime> Pressure::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

}  // namespace torchfea
