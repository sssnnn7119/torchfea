#include "part/surface/base_surface.h"

#include "part/part.h"
#include "serialization/archive.h"

#include <c10/util/ArrayRef.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace torchfea
{
    void BaseSurfaceDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.integer(this->m_elems.size());
        for (const auto &face : this->m_elems)
        {
            p_out.indices(face);
        }
    }

    std::shared_ptr<const BaseSurfaceDefinition> BaseSurfaceDefinition::deserialize(archive::Reader &p_in)
    {
        const auto record = p_in.begin_record();
        const auto name = p_in.text();
        const auto &types = BaseSurfaceDefinition::_registry();
        const auto type = std::ranges::find(types, name, &BaseSurfaceDefinition::Type::m_name);
        return type == types.end() ? nullptr : type->read_fields(p_in);
    }

    std::shared_ptr<const BaseSurfaceDefinition> BaseSurfaceDefinition::Type::read_fields(archive::Reader &p_in) const
    {
        std::vector<std::vector<int64_t>> faces;
        for (auto count = p_in.count(); count; --count)
        {
            const auto &face = faces.emplace_back(p_in.indices());
            TORCH_CHECK(face.size() == this->m_node_count, "Invalid face width for ", this->m_name);
        }
        return this->m_create(std::move(faces));
    }

    BaseSurfaceDefinition::Registry &BaseSurfaceDefinition::_registry()
    {
        static Registry types;
        return types;
    }

    void BaseSurface::shallow_copy(BaseSurface &p_copy, const torch::Device p_device) const
    {
        p_copy.m_device = p_device;
        if (!this->m_connectivity.defined())
        {
            return;
        }
        p_copy.m_connectivity = this->m_connectivity.to(p_device);
        p_copy.m_nodes = this->m_nodes.to(p_device);
        p_copy.m_shape = this->m_shape.to(p_device);
        p_copy.m_weights = this->m_weights.to(p_device);
        p_copy.m_jacobian = this->m_jacobian.to(p_device);
        p_copy.m_det_jacobian = this->m_det_jacobian.to(p_device);
        p_copy.m_points = this->m_points.to(p_device);
        p_copy.m_normals = this->m_normals.to(p_device);
        p_copy.m_indices = this->m_indices.to(p_device);
    }

    void BaseSurface::prepare()
    {
        const auto &rule = this->quadrature();
        const auto node_count = rule.m_shape.size(2);
        const auto &rows = this->get_definition().m_elems;
        std::vector<int64_t> connectivity;
        connectivity.reserve(rows.size() * static_cast<std::size_t>(node_count));
        for (const auto &face : rows)
        {
            TORCH_CHECK(face.size() == static_cast<std::size_t>(node_count),
                        "Surface connectivity row width must match its interpolation type.");
            connectivity.insert(connectivity.end(), face.begin(), face.end());
        }
        const auto surface = this->get_parent().lock();
        const auto part = surface ? surface->get_parent().lock() : nullptr;
        TORCH_CHECK(part, "Surface geometry requires its parent part.");
        const auto &nodes = part->m_nodes;
        const auto faces =
            torch::tensor(connectivity, torch::TensorOptions().dtype(torch::kLong).device(nodes.device()))
                .reshape({static_cast<int64_t>(rows.size()), node_count});
        const auto reference = nodes.index_select(0, faces.flatten()).reshape({faces.size(0), node_count, 3});
        const auto shape = rule.m_shape.to(nodes);
        const auto jacobian = torch::einsum("qma,eai->eqim", {shape.slice(1, 1), reference});
        this->m_connectivity = faces;
        this->m_nodes = reference;
        this->m_shape = shape;
        this->m_weights = rule.m_weights.to(nodes);
        this->m_jacobian = jacobian;
        this->m_det_jacobian = torch::linalg_det(torch::einsum("eqim,eqin->eqmn", {jacobian, jacobian})).sqrt();
        this->m_points = torch::einsum("qa,eai->eqi", {shape.select(1, 0), reference});
        this->m_normals = torch::cross(jacobian.select(3, 0), jacobian.select(3, 1), 2);
        this->m_indices = faces.unsqueeze(-1) * 3 + torch::arange(3, faces.options());
    }

    SurfaceQuadrature BaseSurface::make_rule(const std::span<const double> p_shape, const int64_t p_node_count,
                                             const std::span<const double> p_weights)
    {
        const auto shape = torch::tensor(c10::ArrayRef<double>(p_shape.data(), p_shape.size()), torch::kDouble)
                               .reshape({static_cast<int64_t>(p_weights.size()), 3, p_node_count});
        const auto weights = torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        return {shape, weights};
    }
} // namespace torchfea
