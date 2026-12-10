#include "controller.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/couple.h"
#include "model/elements/elements.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/single_dof_joint.h"
#include "solver/static/solver.h"

#include <torch/script.h>

#include <fstream>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    TORCH_CHECK(p_argc == 2);
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto fixture = torch::jit::load(p_argv[1]);
    FEAController controller;
    const auto a = std::make_shared<Assembly>();
    controller.m_assembly = a;
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::zeros(3)), "wall-rp");
    for (int i = 0; i < 5; ++i)
    {
        const auto suffix = std::to_string(i);
        const auto part_name = "link-part-" + suffix;
        const auto instance_name = "link-" + suffix;
        const auto rp = instance_name + "-rp";
        const auto part = std::make_shared<Part>(fixture.attr("nodes" + suffix).toTensor());
        const auto element = initialize_element("C3D4", fixture.attr("labels" + suffix).toTensor(),
                                                fixture.attr("cells" + suffix).toTensor());
        element->set_materials(std::make_shared<LinearElastic>(2.e10, .30));
        element->set_density(torch::tensor(780.));
        part->add_element(element, "C3D4");
        part->add_node_set("all", fixture.attr("all" + suffix).toTensor());
        a->add_part(part, part_name);
        a->add_instance(std::make_shared<Instance>(part_name), instance_name);
        a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({(i + 1) * .4, 0., 0.})), rp);
        a->add_constraint(std::make_shared<Couple>(instance_name, "all", rp), instance_name + "-couple");
        a->add_load(
            std::make_shared<BodyForce>(instance_name, "C3D4", std::vector<double>{0., -780. * 9.81, 0.}),
            instance_name + "-gravity");
        const auto previous = i ? "link-" + std::to_string(i - 1) + "-rp" : "wall-rp";
        a->add_load(std::make_shared<SingleDoFJoint>(previous, rp, torch::tensor({i * .4, 0., 0.}),
                                                     torch::tensor({0., 0., 0., 0., 0., 1.}), 1.e7),
                    "hinge-" + std::to_string(i + 1));
    }
    a->add_boundary(
        std::make_shared<BoundaryConditionRp>("wall-rp", std::vector<int64_t>{0, 1, 2, 3, 4, 5}),
        "wall-hinge-boundary");
    a->add_boundary(std::make_shared<BoundaryConditionRp>("link-4-rp", std::vector<int64_t>{1, 2}),
                    "tip-fixed-yz");
    a->add_load(std::make_shared<ConcentrateForce>("link-4-rp", std::vector<double>{40., 0., 0.}),
                "tip-horizontal-force");
    controller.m_solver = std::make_shared<StaticImplicitSolver>(300, 1.e-7);
    const auto deck = controller.to_inp(false, .1, 1.e-6, .1, 1000, true);
    const auto path = std::filesystem::path(p_argv[1]).replace_extension(".inp");
    deck.to_inp(path);
    std::ifstream job(path);
    int coupling_count = 0;
    int connector_count = 0;
    for (std::string line; std::getline(job, line);)
    {
        const auto keyword = line.substr(0, line.find(','));
        coupling_count += keyword == "*COUPLING";
        connector_count += keyword == "*CONNECTOR SECTION";
    }
    TORCH_CHECK(coupling_count == 5 && connector_count == 5);
    controller.initialize();
    std::vector<torch::Tensor> initial_rgc;
    for (const auto &segment : controller.m_solver->m_RGC)
    {
        initial_rgc.push_back(torch::zeros_like(segment));
    }
    for (int i = 0; i < 5; ++i)
    {
        initial_rgc.at(a->get_reference_point("link-" + std::to_string(i) + "-rp")->m_RGC_index)[0] =
            (i + 1) * 40. / 1.e7;
    }
    const auto result =
        std::dynamic_pointer_cast<StaticResult>(controller.solve(controller.RGC2GC(initial_rgc), false));
    TORCH_CHECK(result->m_converged && result->m_GC.numel() == 28);
    TORCH_CHECK(torch::allclose(result->m_GC, fixture.attr("solution").toTensor(), 1.e-7, 1.e-9));
    TORCH_CHECK(a->assemble_force({}, result->m_GC).abs().max().item<double>() < 1.e-6);
}
