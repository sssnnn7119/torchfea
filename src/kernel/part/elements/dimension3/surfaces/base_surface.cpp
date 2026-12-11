#include "part/elements/dimension3/surfaces/base_surface.h"

#include "energy_provider.h"

#include <c10/util/ArrayRef.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace torchfea
{

    std::shared_ptr<const SurfaceRuntime> BaseSurface::build_runtimes(const torch::Tensor &p_nodes, RuntimeBuild &p_build)
    {
        return this->_link_runtime(p_build, std::make_shared<SurfaceRuntime>(this->get_definition(),
                                                                             this->quadrature(), p_nodes));
    }
    SurfaceRuntime::SurfaceRuntime(const SurfaceDefinition &p_definition, const SurfaceQuadrature &p_quadrature,
                                const torch::Tensor &p_nodes)
    {
        const auto &rule = p_quadrature;
        const auto node_count = rule.m_shape.size(2);
        const auto &definition = p_definition;
        std::vector<int64_t> connectivity;
        connectivity.reserve(definition.m_elems.size() * static_cast<std::size_t>(node_count));
        for (const auto &face : definition.m_elems)
        {
            TORCH_CHECK(face.size() == static_cast<std::size_t>(node_count),
                        "Surface connectivity row width must match its interpolation type.");
            connectivity.insert(connectivity.end(), face.begin(), face.end());
        }
        const auto nodes = p_nodes.to(torch::kDouble);
        const auto faces =
            torch::tensor(connectivity, torch::TensorOptions().dtype(torch::kLong).device(nodes.device()))
                .reshape({static_cast<int64_t>(definition.m_elems.size()), node_count});
        const auto reference = nodes.index_select(0, faces.flatten()).reshape({faces.size(0), node_count, 3});
        const auto shape = rule.m_shape.to(nodes);
        const auto indices = faces.unsqueeze(-1) * 3 + torch::arange(3, faces.options());
        const auto jacobian = torch::einsum("qma,eai->eqim", {shape.slice(1, 1), reference});
        const auto area = torch::linalg_det(torch::einsum("eqim,eqin->eqmn", {jacobian, jacobian})).sqrt();
        const auto points = torch::einsum("qa,eai->eqi", {shape.select(1, 0), reference});
        const auto normals = torch::cross(jacobian.select(3, 0), jacobian.select(3, 1), 2);
        this->m_device = nodes.device();
        this->m_elems = definition.m_elems;
        this->m_connectivity = faces;
        this->m_nodes = reference;
        this->m_shape = shape;
        this->m_weights = rule.m_weights.to(nodes);
        this->m_jacobian = jacobian;
        this->m_det_jacobian = area;
        this->m_points = points;
        this->m_normals = normals;
        this->m_tangent_indices = ForceAndTangent::coo_indices(indices.flatten(1));
        this->m_indices = indices;
    }
    SurfaceQuadrature BaseSurface::make_rule(const std::span<const double> p_shape,
                                             const int64_t p_node_count,
                                             const std::span<const double> p_weights)
    {
        const auto shape =
            torch::tensor(c10::ArrayRef<double>(p_shape.data(), p_shape.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), 3, p_node_count});
        const auto weights =
            torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        return {shape, weights};
    }
}  // namespace torchfea
