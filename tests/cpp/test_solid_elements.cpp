#include "model/elements/elements.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/part.h"
#include "model/elements/materials/linear_elastic.h"

#include <torch/autograd.h>

namespace
{
    /// Verifies that keyed lookups and registration-order traversal agree after mutations.
    void check_registration_order(const torch::Tensor &p_nodes)
    {
        class Block : public torchfea::C3D4
        {
          public:
            using BaseElement::_iter_material_values;
            using C3D4::C3D4;
        };
        const auto connectivity = torch::tensor({{0, 1, 2, 3}});
        const auto block = std::make_shared<Block>(torch::tensor({1}), connectivity);
        const auto first = std::make_shared<torchfea::LinearElastic>(1., .3);
        const auto second = std::make_shared<torchfea::LinearElastic>(2., .3);
        block->set_materials(first, "z");
        block->set_materials(second, "a");
        TORCH_CHECK(block->_iter_material_values().front() == first);
        block->set_materials(second, "z");
        block->delete_material("z");
        block->set_materials(first, "z");
        TORCH_CHECK(block->_iter_material_values().front() == second);
        block->set_materials({{"z", second}, {"a", first}});
        TORCH_CHECK(block->_iter_material_values().front() == first);

        const auto other = std::make_shared<Block>(torch::tensor({2}), connectivity);
        other->set_materials(first);
        torchfea::Part part(p_nodes);
        part.add_element(block, "z");
        part.add_element(other, "a");
        part.add_element(block, "z");
        part.add_surface_set("z", {{torch::tensor({1}), 0}});
        part.add_surface_set("a", {{torch::tensor({2}), 1}});
        part.add_surface_set("z", {{torch::tensor({1}), 2}});
        part.initialize();
        TORCH_CHECK(part.m_surfaces.keys() == std::vector<std::string>({"z", "a"}));
        const auto U = p_nodes * 0.03;
        const auto first_force = block->structural_Force(U, {}, true)[1];
        const auto second_force = other->structural_Force(U, {}, true)[1];
        TORCH_CHECK(!torch::allclose(first_force, second_force));
        TORCH_CHECK(torch::equal(part.structural_force(U)[1], torch::cat({first_force, second_force})));
        part.delete_element("z");
        part.add_element(block, "z");
        TORCH_CHECK(torch::equal(part.structural_force(U)[1], torch::cat({second_force, first_force})));
    }

    /// Checks face multiplicity, midside nodes and selection in connectivity order.
    void check_surface_selection()
    {
        const auto elems = torch::tensor({{0, 1, 2, 3}, {3, 2, 1, 4}, {1, 2, 3, 5}});
        const auto block = std::make_shared<torchfea::C3D4>(torch::tensor({9, 7, 7}), elems);
        const auto boundary = block->extract_boundary_surface_set();
        TORCH_CHECK(boundary.size() == 4);
        TORCH_CHECK(boundary[0].second == 0 && torch::equal(boundary[0].first, torch::tensor({0})));
        TORCH_CHECK(boundary[2].second == 2 && torch::equal(boundary[2].first, torch::tensor({1, 2})));
        const auto selected = block->extract_surface(0, torch::tensor({8, 7, 7}));
        TORCH_CHECK(selected.size() == 1);
        TORCH_CHECK(torch::equal(selected.front()->m_elems, torch::tensor({{3, 1, 2}, {1, 3, 2}})));
        TORCH_CHECK(block->extract_surface(0, torch::empty({0}, torch::kLong)).empty());

        const auto quadratic = std::dynamic_pointer_cast<torchfea::Element3D>(torchfea::initialize_element(
            "C3D10", torch::tensor({1, 2}),
            torch::tensor({{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 1, 2, 10, 11, 5, 6, 12, 13, 14}})));
        const auto faces = quadratic->extract_boundary_surface_set();
        TORCH_CHECK(faces.size() == 4 && torch::equal(faces.front().first, torch::tensor({0, 1})));
    }

    /// Checks energy, force and tangent for two contributions sharing nodal degrees of freedom.
    void check_block(const std::string &p_type, const torch::Tensor &p_nodes)
    {
        const auto connectivity = torch::arange(p_nodes.size(0), torch::kLong).repeat({2, 1});
        const auto block = std::dynamic_pointer_cast<torchfea::Element3D>(
            torchfea::initialize_element(p_type, torch::tensor({17, 29}), connectivity));
        block->initialize(p_nodes);
        const auto x = torch::tensor(1.2).requires_grad_(true);
        const auto material = std::make_shared<torchfea::LinearElastic>(x.square(), 0.3);
        block->set_materials(material, "first", torch::tensor({0, 0}));
        block->set_materials(material, "second", torch::tensor({1}));

        const auto U = (p_nodes * 0.03).detach().requires_grad_(true);
        const auto Ea = block->potential_Energy(U);
        const auto grad = torch::autograd::grad({Ea}, {U, x}, {}, true, true);
        const auto result = block->structural_Force(U);
        const auto force = torch::zeros_like(U.flatten()).index_add(0, result[0], result[1]);
        TORCH_CHECK(torch::allclose(grad[0].flatten(), force, 1e-9, 1e-10));
        TORCH_CHECK(torch::allclose(grad[1], 2 * Ea / x, 1e-9, 1e-10));
        const auto d = torch::cos(torch::arange(U.numel(), U.options())).reshape_as(U);
        const auto hv = torch::autograd::grad({(grad[0] * d).sum()}, {U})[0];
        const auto K = torch::sparse_coo_tensor(result[2], result[3], {U.numel(), U.numel()}).to_dense();
        TORCH_CHECK(torch::allclose(hv.flatten(), K.mv(d.flatten()), 1e-8, 1e-9));
        const auto only = block->structural_Force(U, {}, true);
        TORCH_CHECK(only.size() == 2 && torch::equal(only[0], result[0]) && torch::equal(only[1], result[1]));
        TORCH_CHECK(torch::allclose(block->get_deformation_gradient(U), 1.03 * torch::eye(3), 1e-10, 1e-12));
        TORCH_CHECK(torch::allclose(block->get_volumn(U), block->get_volumn() * std::pow(1.03, 3)));
        TORCH_CHECK(block->extract_boundary_surface_set().empty());
        block->delete_material();
        block->set_materials(material);
        TORCH_CHECK(torch::allclose(block->potential_Energy(U), Ea));
        torchfea::Part part(p_nodes);
        TORCH_CHECK(part.add_element(block) == "element-0");
        part.add_surface_set("faces", {{torch::tensor({17}), 0}, {torch::tensor({29}), 1}});
        part.initialize();
        TORCH_CHECK(torch::allclose(part.potential_energy(U), Ea));
        const auto stiffness = part.structural_stiffness(U);
        const auto residual = part.structural_force(U);
        for (size_t i = 0; i < stiffness.size(); ++i)
        {
            TORCH_CHECK(torch::equal(stiffness[i], result[i]));
        }
        TORCH_CHECK(torch::equal(residual[0], stiffness[0]) && torch::equal(residual[1], stiffness[1]));
        TORCH_CHECK(part.m_surfaces.get_trimesh("faces").size(1) == 3);
        for (const auto &surf : part.m_surfaces.get_elements("faces"))
        {
            const auto normal = surf->get_gaussian_normal(p_nodes);
            TORCH_CHECK(torch::allclose(normal.square().sum(-1).sqrt(), surf->m_det_Jacobian));
            const auto gp = surf->gaussian_points_position(p_nodes);
            TORCH_CHECK(torch::allclose(surf->gaussian_points_position(p_nodes + 1.), gp + 1.));
            const auto local = torch::tensor({{0.2, 0.3}}).requires_grad_(true);
            const auto [N, dN, d2N] = surf->evaluate_shape_functions(local);
            TORCH_CHECK(torch::allclose(N.sum(-1), torch::ones({1})));
            for (int64_t a = 0; a < N.size(-1); ++a)
            {
                const auto gradN = torch::autograd::grad({N.select(-1, a).sum()}, {local}, {}, true)[0];
                TORCH_CHECK(torch::allclose(dN.select(-1, a), gradN));
                for (int64_t i = 0; i < 2; ++i)
                {
                    const auto grad_dN =
                        torch::autograd::grad({dN.select(-1, a).select(-1, i).sum()}, {local}, {}, true)[0];
                    TORCH_CHECK(torch::allclose(d2N.select(-1, a).select(-2, i), grad_dN));
                }
            }
        }
        const auto required = torch::zeros({p_nodes.size(0) + 1, 3}, torch::kBool);
        block->set_required_DoFs(required);
        TORCH_CHECK(required.sum().item<int64_t>() == U.numel());

        // Reinitialization must adapt reference tables to the current geometry,
        // even when its options differ from those used to construct the block.
        const auto reference_points = block->get_gaussian_points(p_nodes);
        const auto reference_volume = block->get_volumn();
        const auto nodes_float = p_nodes.to(torch::kFloat).detach().requires_grad_(true);
        const auto previous_dtype = c10::get_default_dtype();
        c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kFloat));
        block->initialize(nodes_float);
        const auto points_float = block->get_gaussian_points(nodes_float);
        const auto volume_float = block->get_volumn();
        TORCH_CHECK(points_float.scalar_type() == torch::kFloat);
        TORCH_CHECK(volume_float.scalar_type() == torch::kFloat);
        TORCH_CHECK(torch::allclose(points_float.to(reference_points), reference_points, 1e-6, 1e-7));
        TORCH_CHECK(torch::allclose(volume_float.to(reference_volume), reference_volume, 1e-6, 1e-7));
        const auto geometry_grad = torch::autograd::grad({volume_float}, {nodes_float}).at(0);
        TORCH_CHECK(torch::isfinite(geometry_grad).all().item<bool>());
        c10::set_default_dtype(previous_dtype);
        block->initialize(p_nodes);
        TORCH_CHECK(torch::allclose(block->get_gaussian_points(p_nodes), reference_points));
        TORCH_CHECK(torch::allclose(block->get_volumn(), reference_volume));
    }

    /// Appends mid-edge nodes in the concrete element's connectivity order.
    torch::Tensor with_midpoints(const torch::Tensor &p_nodes, const torch::Tensor &p_edges)
    {
        return torch::cat(
            {p_nodes, (p_nodes.index({p_edges.select(1, 0)}) + p_nodes.index({p_edges.select(1, 1)})) * 0.5});
    }
} // namespace

/// Exercises the six directly ported volume-element classes.
int main()
{
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto tet = torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
    check_surface_selection();
    check_registration_order(tet);
    const auto wedge = torch::tensor(
        {{0., 0., -1.}, {1., 0., -1.}, {0., 1., -1.}, {0., 0., 1.}, {1., 0., 1.}, {0., 1., 1.}});
    const auto brick = torch::tensor({{-1., -1., -1.},
                                      {1., -1., -1.},
                                      {1., 1., -1.},
                                      {-1., 1., -1.},
                                      {-1., -1., 1.},
                                      {1., -1., 1.},
                                      {1., 1., 1.},
                                      {-1., 1., 1.}});
    const auto retained = torchfea::initialize_surfaces(torch::tensor({{0, 1, 2}}, torch::kLong));
    {
        torchfea::Part part(tet);
        retained->initialize(part);
        part.m_nodes = part.m_nodes.to(torch::kFloat);
    }
    TORCH_CHECK(retained->gaussian_points_position(tet).scalar_type() == torch::kFloat);
    check_block("C3D4", tet);
    check_block("C3D10",
                with_midpoints(tet, torch::tensor({{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}})));
    check_block("C3D6", wedge);
    check_block(
        "C3D15",
        with_midpoints(
            wedge, torch::tensor({{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}})));
    check_block("C3D8", brick);
    check_block("C3D20", with_midpoints(brick, torch::tensor({{0, 1},
                                                              {1, 2},
                                                              {2, 3},
                                                              {3, 0},
                                                              {4, 5},
                                                              {5, 6},
                                                              {6, 7},
                                                              {7, 4},
                                                              {0, 4},
                                                              {1, 5},
                                                              {2, 6},
                                                              {3, 7}})));
}
