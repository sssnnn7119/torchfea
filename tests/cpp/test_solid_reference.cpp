#include "model/elements/elements.h"
#include "model/elements/materials/materials.h"
#include "model/part.h"
#include <torch/script.h>
#include <torch/autograd.h>
#include <filesystem>
#include <iostream>
#include <set>
/// Compares every output buffer in each pinned Python fixture.
int main(int p_argc, char **p_argv)
{
    TORCH_CHECK(p_argc == 2, "Expected the fixture directory.");
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    for (const int n : {4, 6, 8, 10, 15, 20})
    {
        const auto type = "C3D" + std::to_string(n);
        const auto fixture = torch::jit::load((std::filesystem::path(p_argv[1]) / (type + ".pt")).string());
        const auto input = [&](const std::string &p_name) { return fixture.attr(p_name).toTensor(); };
        std::set<std::string> remaining;
        for (const auto &buffer : fixture.named_buffers())
        {
            remaining.insert(buffer.name);
        }
        for (const auto *name : {"nodes", "elems", "tags", "U", "R"})
        {
            remaining.erase(name);
        }
        int64_t count = 0;
        double error = 0;
        const auto check = [&](const std::string &p_name, const torch::Tensor &p_value) {
            TORCH_CHECK(remaining.erase(p_name) == 1, p_name);
            const auto ref = input(p_name);
            TORCH_CHECK(p_value.scalar_type() == ref.scalar_type() && p_value.sizes() == ref.sizes(), p_name);
            count += p_value.numel();
            if (p_value.is_floating_point())
            {
                error = std::max(error, (p_value - ref).abs().max().item<double>());
                TORCH_CHECK(torch::allclose(p_value, ref, 1e-10, 1e-11), type, " ", p_name, " ", error);
            }
            else
            {
                TORCH_CHECK(p_value.equal(ref), p_name);
            }
        };
        const auto block = std::dynamic_pointer_cast<torchfea::Element_3D>(
            torchfea::initialize_element(type, input("tags"), input("elems")));
        const auto nodes = input("nodes");
        block->initialize(nodes);
        const auto U = input("U").requires_grad_(true);
        const auto R = input("R");
        const auto x = torch::tensor(.8).requires_grad_(true);
        block->set_materials(std::make_shared<torchfea::MooneyRivlin>(x * x, .1, 4.5), "a",
                             torch::tensor({0}));
        block->set_materials(std::make_shared<torchfea::LinearElastic>(1.7, .3), "b", torch::tensor({1}));
        const auto E = block->potential_Energy(U, R);
        check("E", E);
        const auto grad = torch::autograd::grad({E}, {U, x});
        check("gradU", grad[0]);
        check("gradx", grad[1]);
        check("P", block->get_gaussian_points(nodes));
        check("d0", block->m_shape_function_d0_gaussian);
        check("d1", block->m_shape_function_d1_gaussian);
        check("d2", block->m_shape_function_d2_gaussian);
        check("gw", block->m_gaussian_weight);
        check("F", block->get_deformation_gradient(U));
        check("W", block->get_potential_energy_density(U));
        check("v0", block->get_volumn());
        check("v", block->get_volumn(U));
        const auto outs = block->structural_Force(U, R);
        for (size_t i = 0; i < outs.size(); ++i)
        {
            check("out" + std::to_string(i), outs[i]);
        }
        const auto [s, C] = block->components_Solid(U);
        check("comp0", s);
        check("comp1", C);
        for (const auto &[ids, k] : block->extract_boundary_surface_set())
        {
            check("face" + std::to_string(k), ids);
        }
        torchfea::Part part(nodes);
        part.add_element(block);
        std::vector<std::pair<torch::Tensor, int64_t>> faces;
        for (int k = 0; k < (n == 4 || n == 10 ? 4 : n == 6 || n == 15 ? 5 : 6); ++k)
        {
            faces.emplace_back(input("tags"), k);
        }
        part.add_surface_set("faces", faces);
        part.initialize();
        check("partE", part.potential_energy(U, R));
        const auto partK = part.structural_stiffness(U, R);
        for (size_t i = 0; i < partK.size(); ++i)
        {
            check("partK" + std::to_string(i), partK[i]);
        }
        const auto partR = part.structural_force(U, R);
        for (size_t i = 0; i < partR.size(); ++i)
        {
            check("partR" + std::to_string(i), partR[i]);
        }
        check("triangles", part.m_surfaces.get_trimesh("faces"));
        const auto surfaces = part.m_surfaces.get_elements("faces");
        for (size_t i = 0; i < surfaces.size(); ++i)
        {
            const auto &surf = surfaces[i];
            const auto stem = "s" + std::to_string(i);
            check(stem + "e", surf->m_elems);
            check(stem + "circ", surf->surf_elems_circ());
            check(stem + "tri", surf->trimesh());
            check(stem + "det", surf->m_det_Jacobian);
            check(stem + "w", surf->m_gaussian_weight);
            check(stem + "gp", surf->gaussian_points_position(nodes + U));
            check(stem + "normal", surf->get_gaussian_normal(nodes + U));
            const auto Ns = surf->evaluate_shape_functions(torch::tensor({{.2, .3}, {-.15, .14}}));
            for (int j = 0; j < 3; ++j)
            {
                check(stem + "N" + std::to_string(j), Ns[j]);
            }
        }
        TORCH_CHECK(remaining.empty(), type, " has unchecked Python output fields");
        std::cout << type << ": " << count << " entries, max absolute difference " << error << std::endl;
    }
}
