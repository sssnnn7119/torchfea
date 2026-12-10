#include "model/assembly.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/couple.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/moment.h"
#include "model/loads/penalty_dof.h"
#include "solver/static/solver.h"

#include <torch/autograd.h>
#include <torch/script.h>

#include <set>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto a = std::make_shared<Assembly>();
    const auto part =
        std::make_shared<Part>(torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}));
    const auto block = std::make_shared<C3D4>(torch::tensor({1}), torch::tensor({{0, 1, 2, 3}}));
    block->set_materials(std::make_shared<MooneyRivlin>(.6, .1, 4.5));
    part->add_element(block, "tet");
    part->add_node_set("base", torch::tensor({0, 1, 2}));
    part->add_node_set("tip", torch::tensor({3}));
    a->add_part(part, "solid");
    a->add_instance(
        std::make_shared<Instance>("solid", torch::tensor({.1, .2, .3}), torch::tensor({0., 0., .25})),
        "ins");
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({.15, .18, 1.3})), "rp");
    a->add_constraint(std::make_shared<Couple>("ins", "tip", "rp"), "couple");
    a->add_boundary(std::make_shared<BoundaryCondition>("ins", "base"), "base");
    a->add_boundary(std::make_shared<BoundaryConditionRp>("rp", std::vector<int64_t>{0, 1, 3, 4}), "guide");
    a->add_load(std::make_shared<ConcentrateForce>("rp", std::vector<double>{0., 0., .015}), "force");
    a->add_load(std::make_shared<Moment>("rp", std::vector<double>{0., 0., .0001}), "moment");
    a->add_load(std::make_shared<BodyForce>("ins", "tet", std::vector<double>{0., 0., -.001}), "body");
    a->add_load(std::make_shared<PenaltyDof>("rp", 5, 0., .9, "rp"), "penalty");
    a->initialize();
    std::optional<torch::jit::Module> fixture;
    std::set<std::string> remaining;
    if (p_argc > 1)
    {
        fixture = torch::jit::load(p_argv[1]);
        for (const auto &buffer : fixture->named_buffers())
        {
            remaining.insert(buffer.name);
        }
    }
    const auto check = [&](const std::string &p_name, const torch::Tensor &p_value) {
        if (!fixture)
        {
            return;
        }
        const auto ref = fixture->attr(p_name).toTensor();
        TORCH_CHECK(remaining.erase(p_name) == 1 && p_value.sizes() == ref.sizes() &&
                        p_value.scalar_type() == ref.scalar_type(),
                    p_name);
        if (ref.is_floating_point())
        {
            TORCH_CHECK(torch::allclose(p_value, ref, 1e-9, 1e-11), p_name);
        }
        else
        {
            TORCH_CHECK(torch::equal(p_value, ref), p_name);
        }
    };
    const auto gc = torch::tensor({.02, .03}).requires_grad_(true);
    const auto rgc = a->_GC2RGC(gc);
    const auto [R0, Ki0, Kv0] = a->_assemble_generalized_Matrix(rgc);
    const auto [R, Ki, Kv] = a->assemble_Stiffness_Matrix({}, gc);
    const auto energy = a->_total_Potential_Energy({}, gc);
    const auto grad = torch::autograd::grad({energy}, {gc})[0];
    check("gc", gc);
    check("mask", a->m_RGC_remain_index_flatten);
    check("starts", torch::tensor(a->m_RGC_list_indexStart));
    check("gc_starts", torch::tensor(a->m_GC_list_indexStart));
    check("instance_nodes", a->get_instance("ins")->get_nodes());
    check("R0", R0);
    check("Ki0", Ki0);
    check("Kv0", Kv0);
    check("R", R);
    check("Ki", Ki);
    check("Kv", Kv);
    check("force", a->assemble_force({}, gc));
    check("energy", energy);
    check("grad", grad);
    check("rebuilt", a->_RGC2GC(rgc));
    TORCH_CHECK(torch::allclose(grad, R, 1e-9, 1e-11));
    for (size_t i = 0; i < rgc.size(); ++i)
    {
        check("rgc" + std::to_string(i), rgc[i]);
    }
    auto wc = a->get_work_conditions();
    wc.m_load_enabled.at("moment") = false;
    a->set_work_conditions(wc);
    check("disabled", a->assemble_force({}, gc));
    wc.m_load_enabled.at("moment") = true;
    a->set_work_conditions(wc);
    StaticImplicitSolver solver(10000, 1e-5, .5);
    solver.initialize(a);
    const auto result = std::dynamic_pointer_cast<StaticResult>(solver.solve({}, true));
    TORCH_CHECK(result->m_converged);
    TORCH_CHECK(a->assemble_force({}, result->m_GC).abs().max().item<double>() < 1e-6);
    check("solution", result->m_GC);
    for (const auto &item : result->m_jacobian)
    {
        check("jac_" + item.first, item.second);
    }
    const auto reordered = solver.get_jacobian(*result, std::vector<std::string>{"moment", "force"});
    TORCH_CHECK(reordered.size() == 2);
    for (const auto &[name, values] : reordered)
    {
        TORCH_CHECK(torch::allclose(values, result->m_jacobian.at(name), 1e-9, 1e-11));
    }
    const auto design = torch::tensor({0.6}).sqrt();
    const auto apply = [](Assembly &p_assembly, const torch::Tensor &p_design_leaf) {
        const auto material = std::dynamic_pointer_cast<MooneyRivlin>(
            p_assembly.get_part("solid")->m_elems.at("tet")->m_materials.at("material-0"));
        material->m_c10 = p_design_leaf.square();
    };
    const auto objective = [](StaticResult &p_state, Assembly &p_assembly) {
        const auto material = std::dynamic_pointer_cast<MooneyRivlin>(
            p_assembly.get_part("solid")->m_elems.at("tet")->m_materials.at("material-0"));
        return p_state.m_GC.square().sum() + 0.2 * material->m_c10.sum();
    };
    check("sensitivity", solver.get_sensitivity(*result, design, apply, objective));
    TORCH_CHECK(!result->m_GC.requires_grad() && !result->m_K_solver);
    check("jac_sensitivity",
          solver.get_jacobian_sensitivity(
              *result, design, {"force"}, apply, [&](StaticResult &p_state, Assembly &p_assembly) {
                  return objective(p_state, p_assembly) + p_state.m_jacobian.at("force").square().sum();
              }));
    auto second_condition = a->get_work_conditions();
    second_condition.m_load_info.at("force") = torch::tensor({0., 0., 0.008});
    a->set_work_conditions(second_condition);
    const auto second = std::dynamic_pointer_cast<StaticResult>(solver.solve({}, true));
    check("multistep",
          solver.get_jacobian_sensitivity_multistep(
              {*result, *second}, design, {"force"}, apply,
              [](const std::vector<std::reference_wrapper<StaticResult>> &p_states, Assembly &p_assembly) {
                  const auto &first = p_states[0].get();
                  const auto &last = p_states[1].get();
                  return (first.m_jacobian.at("force") - .4 * last.m_jacobian.at("force")).square().sum() +
                         first.m_GC.sum() + .3 * last.m_GC.square().sum();
              }));
    StaticImplicitSolver stopped_solver(0, 1e-5, .5, 1., 1e-4, .5, 1.5, 2);
    const auto retained_GC = solver.m_GC.clone();
    stopped_solver.initialize(a);
    const auto initial = torch::zeros_like(second->m_GC);
    const auto stopped = std::dynamic_pointer_cast<StaticResult>(stopped_solver.solve(initial));
    TORCH_CHECK(!stopped->m_converged && torch::equal(stopped->m_GC, initial));
    const auto load = std::dynamic_pointer_cast<ContinuousLoad>(a->get_load("force"));
    const auto factor = std::get<double>(load->get_continuation_factor());
    TORCH_CHECK(factor == 0.);
    check("cutback_solution", stopped->m_GC);
    check("cutback_factor", torch::scalar_tensor(factor, initial.options()));

    // A rejected trial retains its explicit initial state for the next solve.
    const auto warm_start = torch::full_like(initial, .02);
    const auto retained = stopped_solver.solve(warm_start);
    TORCH_CHECK(!retained->m_converged && torch::equal(retained->m_GC, warm_start));
    auto free_condition = a->get_work_conditions();
    free_condition.m_boundary_enabled.at("guide") = false;
    a->set_work_conditions(free_condition);
    // Releasing four prescribed reference-point DoFs must preserve the other two coordinates.
    const auto resumed = stopped_solver.solve();
    TORCH_CHECK(!resumed->m_converged &&
                torch::equal(resumed->m_GC, torch::tensor({0., 0., .02, 0., 0., .02})));
    TORCH_CHECK(torch::equal(solver.m_GC, retained_GC));
    TORCH_CHECK(remaining.empty());
}
