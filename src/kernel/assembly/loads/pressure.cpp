#include "assembly/loads/pressure.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"
#include "utils/rotation.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<PressureDefinition>();
    } // namespace

    void PressureDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_surface_name);
    }

    std::shared_ptr<const LoadDefinition> PressureDefinition::read_fields(archive::Reader &p_in)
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

    void Pressure::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        assembly->get_instance(def.m_instance_name).set_surface_dofs(def.m_surface_name, p_mask);
    }

    void Pressure::bind_parent(std::weak_ptr<const Assembly> p_parent)
    {
        AssemblyMember::bind_parent(std::move(p_parent));
        const auto &def = this->get_definition();
        const auto assembly = this->get_parent().lock();
        const auto &part = assembly->get_instance(def.m_instance_name).get_part();
        const auto surfaces = part.get_surfaces(def.m_surface_name);
        this->m_surfaces.assign(surfaces.begin(), surfaces.end());
    }

    void Pressure::prepare()
    {
        const auto assembly = this->get_parent().lock();
        const auto &instance = assembly->get_instance(this->get_definition().m_instance_name);
        // A single pressure can span triangles and quadrilaterals sharing the same edges.
        std::vector<torch::Tensor> connectivity;
        std::vector<torch::Tensor> nodes;
        for (const auto &surface : this->get_surfaces())
        {
            connectivity.push_back(surface->m_connectivity);
            nodes.push_back(surface->m_connectivity.flatten());
        }
        std::tie(this->m_tangent_indices, this->m_index_matrix_coalesce) = ForceAndTangent::coo_indices(
            connectivity, instance.get_part().get_node_count(), instance.get_rgc_slice().first);
        const auto [loaded, inverse, counts] = torch::_unique2(torch::cat(nodes), true, true, false);
        this->m_reference = instance.get_nodes(loaded);
        this->m_force_indices = instance.get_node_rgc_indices(loaded);
        this->m_index_force_coalesce = inverse;
    }

    std::vector<std::shared_ptr<const BaseSurface>> Pressure::get_surfaces() const
    {
        std::vector<std::shared_ptr<const BaseSurface>> surfaces;
        surfaces.reserve(this->m_surfaces.size());
        for (const auto &link : this->m_surfaces)
        {
            auto surface = link.lock();
            TORCH_CHECK(surface, "The pressure surface has expired.");
            surfaces.push_back(std::move(surface));
        }
        return surfaces;
    }

    torch::Tensor Pressure::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto pressure = this->_get_values()[0];
        auto volume = torch::zeros({}, p_rgc.options());
        for (const auto &[surface, frame] : this->_frames(p_rgc))
        {
            const auto determinant =
                (frame.select(2, 0) * torch::cross(frame.select(2, 1), frame.select(2, 2), 2)).sum(2);
            volume = volume + (surface->m_weights.unsqueeze(1) * determinant).sum() / 3.;
        }
        return -pressure * volume;
    }

    std::shared_ptr<LoadParameters> Pressure::interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     const double p_alpha) const
    {
        const auto *target = dynamic_cast<const PressureParameters *>(&p_target);
        const auto *start = dynamic_cast<const PressureParameters *>(p_start);
        TORCH_CHECK(target && target->m_values.defined() && (!p_start || start), "Expected PressureParameters.");
        const auto &end = target->m_values;
        if (p_alpha == 1.)
        {
            return std::make_shared<PressureParameters>(*target);
        }
        const auto begin = start ? start->m_values : torch::zeros_like(end);
        return std::make_shared<PressureParameters>(torch::lerp(begin, end, p_alpha));
    }

    std::vector<std::pair<std::shared_ptr<const BaseSurface>, torch::Tensor>> Pressure::_frames(
        const torch::Tensor &p_rgc) const
    {
        const auto positions = this->m_reference + p_rgc.index_select(0, this->m_force_indices).view({-1, 3});
        const auto face_nodes = positions.index_select(0, this->m_index_force_coalesce);
        std::vector<std::pair<std::shared_ptr<const BaseSurface>, torch::Tensor>> frames;
        frames.reserve(this->m_surfaces.size());
        // The inverse map follows the same face-group order as the force assembly.
        int64_t start = 0;
        for (const auto &surface : this->get_surfaces())
        {
            const auto count = surface->m_connectivity.numel();
            const auto nodes = face_nodes.narrow(0, start, count).view_as(surface->m_nodes);
            frames.emplace_back(surface, torch::einsum("qka,fai->qfki", {surface->m_shape, nodes}));
            start += count;
        }
        return frames;
    }

    ForceAndTangent Pressure::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> tangents;
        const auto scale = -this->_get_values()[0] / 3.;
        for (const auto &[surface, frame] : this->_frames(p_rgc))
        {
            const auto &shape = surface->m_shape;
            const auto &weights = surface->m_weights;
            const auto cofactors = torch::cross(frame.roll({-1}, {2}), frame.roll({-2}, {2}), 3);
            forces.push_back(torch::einsum("qka,qfki,q->fai", {shape, cofactors, weights}).reshape({-1, 3}));
            if (p_tangent)
            {
                const auto columns = skew_symmetric(frame.reshape({-1, 3, 3}));
                const auto a = columns.select(1, 0);
                const auto b = columns.select(1, 1);
                const auto c = columns.select(1, 2);
                const auto zero = torch::zeros_like(a);
                const auto hessian =
                    torch::cat(
                        {torch::cat({zero, -c, b}, 2), torch::cat({c, zero, -a}, 2), torch::cat({-b, a, zero}, 2)}, 1)
                        .reshape({frame.size(0), frame.size(1), 3, 3, 3, 3});
                tangents.push_back(
                    torch::einsum("qka,qfkilj,qlb,q->fabij", {shape, hessian, shape, weights}).reshape({-1, 9}));
            }
        }

        const auto force =
            p_rgc.new_zeros({this->m_force_indices.numel() / 3, 3})
                .index_add_(0, this->m_index_force_coalesce, forces.size() == 1 ? forces.front() : torch::cat(forces));
        const ForceContribution response{this->m_force_indices, scale * force.flatten()};
        if (!p_tangent)
        {
            return {response, {}, {}};
        }
        const auto values = p_rgc.new_zeros({this->m_tangent_indices.size(1) / 9, 9})
                                .index_add_(0, this->m_index_matrix_coalesce,
                                            tangents.size() == 1 ? tangents.front() : torch::cat(tangents));
        return {response, this->m_tangent_indices, scale * values.flatten()};
    }

    std::shared_ptr<BaseLoad> Pressure::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Pressure>(new Pressure(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;

        if (this->m_reference.defined())
        {
            copy->m_reference = this->m_reference.to(p_device);
            copy->m_force_indices = this->m_force_indices.to(p_device);
            copy->m_index_force_coalesce = this->m_index_force_coalesce.to(p_device);
            copy->m_tangent_indices = this->m_tangent_indices.to(p_device);
            copy->m_index_matrix_coalesce = this->m_index_matrix_coalesce.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
