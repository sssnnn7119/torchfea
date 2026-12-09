#include "controller.h"
#include "detail/numpy_archive.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/couple.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/pressure.h"
#include "solver/static/solver.h"

#include <cstdlib>
#include <memory>
#include <set>
#include <vector>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    TORCH_CHECK(p_argc == 3);
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    FEAController controller;
    const auto assembly = std::make_shared<Assembly>();
    controller.m_assembly = assembly;
    const auto solver = std::make_shared<StaticImplicitSolver>(10000, 1e-10);
    controller.m_solver = solver;
    const auto coordinates =
        torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}, torch::kDouble);
    const auto part = std::make_shared<Part>(coordinates);
    const auto block =
        std::make_shared<C3D4>(torch::tensor({0}, torch::kLong), torch::tensor({{0, 1, 2, 3}}, torch::kLong));
    const auto material = std::make_shared<LinearElastic>(15., .25);
    block->set_materials(material, "material");
    part->add_element(block, "tet");
    part->add_node_set("base", torch::tensor({0, 1, 2}, torch::kLong));
    part->add_node_set("tip", torch::tensor({3}, torch::kLong));
    part->add_surface_set("top", {{torch::tensor({0}, torch::kLong), 2}});
    assembly->add_part(part, "solid");
    const auto zero = torch::zeros({3}, torch::kDouble);
    assembly->add_instance(std::make_shared<Instance>("solid", zero, zero), "instance");
    assembly->add_reference_point(
        std::make_shared<ReferencePoint>(torch::tensor({0., 0., 1.}, torch::kDouble)), "rp");
    assembly->add_boundary(std::make_shared<BoundaryCondition>("instance", "base"), "base");
    assembly->add_boundary(std::make_shared<BoundaryConditionRp>("rp", std::vector<int64_t>{0, 1, 3, 4, 5}),
                           "guide");
    const auto couple = std::make_shared<Couple>("instance", "tip", "rp");
    assembly->add_constraint(couple, "couple");
    const auto pressure = std::make_shared<Pressure>("instance", "top", .02);
    assembly->add_load(pressure, "pressure");

    const auto model_hash = controller.get_model_hash();
    controller.initialize();
    TORCH_CHECK(controller.get_model_hash() == model_hash);
    const auto result = std::dynamic_pointer_cast<StaticResult>(controller.solve({}, false));
    TORCH_CHECK(result->m_converged && result->m_model_hash == model_hash);
    TORCH_CHECK(controller.get_model_hash() == model_hash);
    result->save(p_argv[2]);

    // Work conditions and all solver data may change without changing the model.
    auto condition = assembly->get_work_conditions();
    condition.m_load_info.at("pressure") = torch::tensor({.08}, torch::kDouble);
    condition.m_ins_enabled.at("instance") = false;
    condition.m_load_enabled.at("pressure") = false;
    condition.m_boundary_enabled.at("base") = false;
    condition.m_boundary_enabled.at("guide") = std::nullopt;
    condition.m_constraint_enabled.at("couple") = false;
    controller.set_work_conditions(condition);
    solver->m_GC = torch::ones({17}, torch::kDouble);
    solver->m_RGC = {torch::ones({19}, torch::kDouble)};
    solver->m_tol_error = .01;
    solver->m_maximum_iteration = 2;
    solver->m_initial_increment = .5;
    TORCH_CHECK(controller.get_model_hash() == model_hash);
    controller.m_solver = std::make_shared<StaticImplicitSolver>(20, .001);
    TORCH_CHECK(controller.get_model_hash() == model_hash);
    controller.m_solver.reset();
    TORCH_CHECK(controller.get_model_hash() == model_hash);

    // Reload the saved state, restore its work condition, then rebuild its free-coordinate layout.
    const auto loaded_result = StaticResult::load(p_argv[2]);
    TORCH_CHECK(loaded_result->m_model_hash == controller.get_model_hash());
    controller.set_work_conditions(loaded_result->m_work_conditions.value());
    controller.m_solver = std::make_shared<StaticImplicitSolver>(10000, 1e-10);
    controller.initialize();
    TORCH_CHECK(torch::equal(pressure->m_parameters,
                             loaded_result->m_work_conditions->m_load_info.at("pressure")));
    TORCH_CHECK(assembly->assemble_force({}, loaded_result->m_GC).abs().max().item<double>() < 1e-8);
    controller.save_model(p_argv[1]);
    TORCH_CHECK(load_model(p_argv[1])->get_model_hash() == model_hash);
    const auto archive = torchfea::detail::load_npz(p_argv[2]);
    std::set<std::string> fields;
    for (const auto &item : archive)
    {
        fields.insert(item.first);
    }
    TORCH_CHECK(fields ==
                std::set<std::string>(
                    {"GC", "work_conditions", "total_time", "time_items", "converged", "model_hash"}));

    // Geometric definitions, topology, materials, selections and associations still identify the model.
    part->m_nodes = coordinates + .1;
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    part->m_nodes = coordinates;
    const auto young_modulus = material->m_E;
    material->m_E = young_modulus * 2;
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    material->m_E = young_modulus;
    const auto changed_block = std::make_shared<C3D4>(torch::tensor({0}, torch::kLong),
                                                      torch::tensor({{0, 2, 1, 3}}, torch::kLong));
    changed_block->set_materials(material, "material");
    part->m_elems.at("tet") = changed_block;
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    part->m_elems.at("tet") = block;
    const auto tip = part->m_set_nodes.at("tip");
    part->m_set_nodes.at("tip") = torch::tensor({2}, torch::kLong);
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    part->m_set_nodes.at("tip") = tip;
    pressure->m_surface_set = "base";
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    pressure->m_surface_set = "top";
    assembly->m_loads.at("pressure") =
        std::make_shared<ConcentrateForce>("rp", std::vector<double>{0., 0., .02});
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    assembly->m_loads.at("pressure") = pressure;
    assembly->add_load(std::make_shared<Pressure>("instance", "top", .02), "another-pressure");
    TORCH_CHECK(controller.get_model_hash() != model_hash);
    assembly->m_loads.erase("another-pressure");

    // Random signs on default zero rotations must not create different model identities.
    for (int64_t repeat = 0; repeat < 8; ++repeat)
    {
        assembly->m_instances.at("instance") = std::make_shared<Instance>("solid");
        TORCH_CHECK(controller.get_model_hash() == model_hash);
    }
    return EXIT_SUCCESS;
}
