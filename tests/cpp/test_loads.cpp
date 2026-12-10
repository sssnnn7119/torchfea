#include "model/assembly.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/loads/pressure.h"
#include "model/loads/single_dof_joint.h"
#include "model/loads/spherical_joint.h"
#include "model/loads/spring_rp_point.h"
#include "model/loads/spring_rp_rp.h"

#include "solver/static/solver.h"

#include <torch/autograd.h>
#include <torch/script.h>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto a = std::make_shared<Assembly>();
    const auto part =
        std::make_shared<Part>(torch::tensor({{1., 2., 3.}, {2., 2., 3.}, {1., 3., 3.}, {1., 2., 4.}}));
    const auto block = std::make_shared<C3D4>(torch::tensor({1}), torch::tensor({{0, 1, 2, 3}}));
    block->set_materials(std::make_shared<MooneyRivlin>(.6, .1, 4.5));
    part->add_element(block, "tet");
    std::vector<std::pair<torch::Tensor, int64_t>> faces;
    for (int side = 0; side < 4; ++side)
    {
        faces.emplace_back(torch::tensor({1}), side);
    }
    part->add_surface_set("shell", faces);
    a->add_part(part, "solid");
    a->add_instance(std::make_shared<Instance>("solid"), "ins");
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({0., 0., 0.})), "a");
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({1., 2., -.5})), "b");
    const auto anchor = torch::tensor({.2, -.4, .7});
    const auto pressure = std::make_shared<Pressure>("ins", "shell", 2.3);
    const auto point = std::make_shared<SpringRpPoint>("a", std::vector<double>{1., 2., -.5}, 1.7);
    a->add_load(pressure, "pressure");
    a->add_load(std::make_shared<SpringRpRp>("a", "b", 2.1, 1.3), "pair");
    a->add_load(point, "point");
    a->add_load(std::make_shared<SphericalJoint>("a", "b", anchor, 2.4), "ball");
    a->add_load(
        std::make_shared<SingleDoFJoint>("a", "b", anchor, torch::tensor({1., -.5, .2, .7, -.3, .4}), 3.),
        "slider");
    a->initialize();
    pressure->set_continuation_factor(.35);
    std::optional<torch::jit::Module> fixture;
    if (p_argc > 1)
    {
        fixture = torch::jit::load(p_argv[1]);
    }
    size_t compared = 0;
    const auto check = [&](const std::string &p_name, const torch::Tensor &p_value) {
        if (fixture)
        {
            const auto ref = fixture->attr(p_name).toTensor();
            TORCH_CHECK(ref.sizes() == p_value.sizes() && ref.scalar_type() == p_value.scalar_type(), p_name);
            TORCH_CHECK(ref.is_floating_point() ? torch::allclose(p_value, ref, 1e-9, 1e-11)
                                                : torch::equal(p_value, ref),
                        p_name);
            ++compared;
        }
    };
    for (const std::string key : {"pressure", "pair", "point", "ball", "slider"})
    {
        const auto load = a->get_load(key);
        std::vector<torch::Tensor> masks;
        for (const auto &size : a->m_RGC_size)
        {
            masks.push_back(torch::zeros(size, torch::kBool));
        }
        load->set_required_DoFs(masks);
        for (auto &mask : masks)
        {
            mask = mask.flatten();
        }
        check(key + "_mask", torch::cat(masks));
        const auto parameter = key == "point" ? point->m_k : load->m_parameters;
        parameter.requires_grad_(true);
        for (const std::string label : {"rest", "moving", "large"})
        {
            auto gc = label == "rest" ? torch::zeros({24}) : torch::linspace(-.13, .29, 24);
            if (label == "large")
            {
                gc.slice(0, -3).copy_(torch::tensor({3.3, -.7, .8}));
            }
            gc.requires_grad_(true);
            const auto rgc = a->_GC2RGC(gc);
            const auto prefix = key + "_" + label;
            const auto entries = load->get_stiffness(rgc);
            check(prefix + "_fi", entries.at(0));
            check(prefix + "_fv", entries.at(1));
            check(prefix + "_ki", entries.at(2));
            check(prefix + "_kv", entries.at(3));
            const auto energy = load->get_potential_energy(rgc);
            check(prefix + "_energy", energy);
            const auto gradients = torch::autograd::grad({energy}, {gc, parameter}, {}, true);
            check(prefix + "_grad_gc", gradients.at(0));
            check(prefix + "_grad_param", gradients.at(1));
            const auto only = load->get_stiffness(rgc, true);
            TORCH_CHECK(only.size() == 2 && torch::equal(only[0], entries[0]) &&
                        torch::equal(only[1], entries[1]));
            const auto force = torch::zeros_like(gc).index_add(0, entries[0], entries[1]);
            TORCH_CHECK(torch::allclose(gradients[0], force, 1e-9, 1e-11), prefix);
            const auto direction = torch::linspace(.8, -.6, 24);
            const auto tangent = torch::sparse_coo_tensor(entries[2], entries[3], {24, 24}).to_dense();
            const auto force_gradient = torch::autograd::grad({force.dot(direction)}, {gc})[0];
            TORCH_CHECK(torch::allclose(force_gradient, tangent.t().matmul(direction), 1e-9, 1e-11), prefix);
        }
    }
    auto gc = torch::zeros({24});
    gc.slice(0, 12, 15).copy_(torch::tensor({1., 2., -.5}));
    for (const auto key : {"pair", "point"})
    {
        const auto entries = a->get_load(key)->get_stiffness(a->_GC2RGC(gc));
        TORCH_CHECK(entries[2].sizes() == at::IntArrayRef({2, 0}) &&
                    entries[1].count_nonzero().item<int64_t>() == 0);
    }
    const auto spring = std::make_shared<SpringRpRp>("a", "b", 1.);
    a->add_load(spring, "inferred");
    a->initialize();
    const auto reference = a->_GC2RGC(torch::zeros({24}));
    const auto rest = spring->get_stiffness(reference);
    TORCH_CHECK(torch::count_nonzero(rest[1]).item<int64_t>() == 0);
    TORCH_CHECK(spring->get_potential_energy(reference).item<double>() == 0.);
    check("inferred_length", spring->get_rest_length());
    check("inferred_ki", rest[2]);
    check("inferred_kv", rest[3]);

    const auto length = torch::tensor(1.25).requires_grad_(true);
    spring->set_rest_length(length);
    const auto updated = spring->get_stiffness(reference);
    TORCH_CHECK(torch::equal(updated[0], rest[0]) && torch::equal(updated[2], rest[2]));
    TORCH_CHECK(updated[1].abs().sum().item<double>() > 0.);
    check("updated_fv", updated[1]);
    check("updated_kv", updated[3]);
    const auto updated_energy = spring->get_potential_energy(reference);
    check("updated_energy", updated_energy);
    check("updated_length_gradient", torch::autograd::grad({updated_energy}, {length})[0]);
    a->delete_load("inferred");
    part->add_node_set("base", torch::tensor({0, 1, 2}));
    part->add_node_set("tip", torch::tensor({3}));
    a->add_boundary(std::make_shared<BoundaryCondition>("ins", "base"), "base");
    a->add_boundary(std::make_shared<BoundaryCondition>("ins", "tip", std::vector<int64_t>{0, 1}), "guide");
    a->add_boundary(std::make_shared<BoundaryConditionRp>("a", std::vector<int64_t>{1, 2, 3, 4, 5}),
                    "guide_a");
    a->add_boundary(std::make_shared<BoundaryConditionRp>("b", std::vector<int64_t>{0, 1, 2, 3, 4}),
                    "guide_b");
    pressure->set_pressure(.05);
    a->initialize();
    StaticImplicitSolver solver(10000, 1e-5, .5);
    solver.initialize(a);
    const auto result = std::dynamic_pointer_cast<StaticResult>(solver.solve({}, true));
    TORCH_CHECK(result->m_converged && a->assemble_force({}, result->m_GC).abs().max().item<double>() < 1e-6);
    check("solution", result->m_GC);
    for (const auto &[key, jacobian] : result->m_jacobian)
    {
        check("jac_" + key, jacobian);
    }
    TORCH_CHECK(!fixture || compared == fixture->named_buffers().size());
}
