#include "model/assembly.h"
#include "model/boundarys/boundary_condition.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/surfaces/surfaces.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/loads/contact.h"
#include "model/loads/contact_self.h"
#include "solver/static/solver.h"

#include <torch/autograd.h>
#include <torch/script.h>

#include <iomanip>
#include <iostream>

namespace
{
    using namespace torchfea;

    template <class T> class ObservedContact : public T
    {
    public:
        using T::T;
        const torch::Tensor &pairs() const
        {
            return this->m_point_pairs;
        }
    };

    void model_test(const torch::jit::Module *p_fixture = nullptr)
    {
        const auto a = std::make_shared<Assembly>();
        for (const std::string name : {"upper", "lower"})
        {
            const bool upper = name == "upper";
            const auto nodes =
                upper ? torch::tensor({{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}})
                      : torch::tensor({{0., 0., -.3}, {0., 1., -.3}, {1., 0., -.3}, {0., 0., -1.3}});
            const auto part = std::make_shared<Part>(nodes);
            const auto tet = std::make_shared<C3D4>(torch::tensor({13}), torch::tensor({{0, 1, 2, 3}}));
            tet->set_materials(std::make_shared<MooneyRivlin>(.6, .1, 4.5));
            part->add_element(tet, "volume");
            part->add_surface_set("face", {{torch::tensor({13}), 0}});
            part->add_node_set("fixed", upper ? torch::tensor({1, 2, 3}) : torch::tensor({0, 1, 2, 3}));
            part->add_node_set("tip", torch::tensor({0}));
            a->add_part(part, name);
            a->add_instance(std::make_shared<Instance>(name), name);
        }
        const auto load = std::make_shared<Contact>("upper", "lower", "face", "face", .04, 4.);
        {
            Assembly unnamed;
            TORCH_CHECK(unnamed.add_load(load) == "Contact-0");
            TORCH_CHECK(load->_get_obj_name() == "Serializable.BaseObj.BaseLoad.ContactBase.Contact");
        }
        a->add_load(load, "contact");
        a->initialize();
        const auto gc = torch::zeros_like(a->m_RGC_remain_index_flatten, torch::kDouble).requires_grad_(true);
        const auto rgc = a->_GC2RGC(gc);
        const auto energy = load->get_potential_energy(rgc);
        TORCH_CHECK(energy.item<double>() < 0.);
        const auto entries = load->get_stiffness(rgc);
        const auto gradient = torch::autograd::grad({energy}, {gc})[0];
        const auto force = torch::zeros_like(gc).index_add(0, entries[0], entries[1]);
        TORCH_CHECK(torch::allclose(force, gradient, 1e-9, 1e-12));

        for (const std::string name : {"upper", "lower"})
        {
            a->add_boundary(std::make_shared<BoundaryCondition>(name, "fixed"), name);
        }
        a->add_boundary(std::make_shared<BoundaryCondition>("upper", "tip", std::vector<int64_t>{0, 1}),
                        "guide");
        a->initialize();
        StaticImplicitSolver solver(10000, 1e-10);
        solver.initialize(a);
        const auto result = std::dynamic_pointer_cast<StaticResult>(solver.solve({}, true));
        TORCH_CHECK(result->m_converged &&
                    a->assemble_force({}, result->m_GC).abs().max().item<double>() < 1e-6);
        const auto jacobian = result->m_jacobian.at("contact");
        const auto apply = [](Assembly &p_assembly, const torch::Tensor &p_design) {
            const auto contact = std::dynamic_pointer_cast<Contact>(p_assembly.get_load("contact"));
            contact->set_penalty_distance_f(p_design.square() *
                                        (contact->get_penalty_factor_f().item<double>() / 4.));
        };
        const auto sensitivity =
            solver.get_sensitivity(*result, torch::tensor(.2), apply,
                                   [](StaticResult &p_state, Assembly &) { return p_state.m_GC.sum(); });
        const auto jac_sensitivity = solver.get_jacobian_sensitivity(
            *result, torch::tensor(.2), {"contact"}, apply, [](StaticResult &p_state, Assembly &) {
                return p_state.m_GC.sum() + p_state.m_jacobian.at("contact").square().sum();
            });
        TORCH_CHECK(torch::allclose(sensitivity, .4 * jacobian[0][0], 1e-8, 1e-11));
        const auto first_parameters = result->m_work_conditions.value().m_load_info.at("contact").clone();
        load->m_parameters = load->m_parameters.detach().clone();
        load->set_penalty_factor_f(5.5);
        load->set_penalty_distance_f(.2 * .2 * 5.5 / 4.);
        a->initialize();
        solver.initialize(a);
        const auto second = std::dynamic_pointer_cast<StaticResult>(solver.solve({}, true));
        TORCH_CHECK(second->m_converged);
        const auto second_parameters = second->m_work_conditions.value().m_load_info.at("contact").clone();
        const auto multistep = solver.get_jacobian_sensitivity_multistep(
            {*result, *second}, torch::tensor(.2), {"contact"}, apply,
            [](const std::vector<std::reference_wrapper<StaticResult>> &p_states, Assembly &) {
                const auto &first = p_states[0].get();
                const auto &last = p_states[1].get();
                return first.m_GC.sum() + .3 * last.m_GC.sum() +
                       (first.m_jacobian.at("contact") - .4 * last.m_jacobian.at("contact")).square().sum();
            });
        TORCH_CHECK(torch::equal(first_parameters, result->m_work_conditions.value().m_load_info.at("contact")));
        TORCH_CHECK(torch::equal(second_parameters, second->m_work_conditions.value().m_load_info.at("contact")));
        if (p_fixture)
        {
            TORCH_CHECK(torch::allclose(result->m_GC, p_fixture->attr("solution").toTensor(), 1e-8, 1e-11));
            TORCH_CHECK(torch::allclose(jacobian, p_fixture->attr("load_jacobian").toTensor(), 1e-8, 1e-11));
            const auto fd = p_fixture->attr("jac_sensitivity_fd").toTensor();
            const auto adjoints = torch::stack({jac_sensitivity, multistep});
            std::clog << std::setprecision(12) << "Contact Jacobian sensitivity (one state, two states): "
                      << jac_sensitivity.item<double>() << ", " << multistep.item<double>() << '\n';
            TORCH_CHECK(torch::allclose(adjoints.expand_as(fd), fd, 5e-6, 1e-9), "Contact Jacobian adjoints ",
                        adjoints, " vs finite differences ", fd);
            TORCH_CHECK(torch::allclose(sensitivity, p_fixture->attr("sensitivity").toTensor(), 1e-8, 1e-11));
        }
    }

    void reference_test(torch::jit::Module &p_fixture, const int64_t p_case)
    {
        const auto get = [&](const std::string &name) {
            return p_fixture.attr("case" + std::to_string(p_case) + "_" + name).toTensor();
        };
        const auto check = [&](const std::string &name, const torch::Tensor &value) {
            const auto expected = get(name);
            TORCH_CHECK(value.sizes() == expected.sizes() && value.scalar_type() == expected.scalar_type(),
                        "case ", p_case, " ", name);
            TORCH_CHECK(expected.is_floating_point() ? torch::allclose(value, expected, 1e-8, 1e-11)
                                                     : torch::equal(value, expected),
                        "case ", p_case, " ", name);
        };
        const bool self = get("self").item<bool>();
        Assembly a;
        std::vector<torch::Tensor> nodes, rgc;
        for (int i = 0; i < (self ? 1 : 2); ++i)
        {
            const auto index = std::to_string(i);
            const std::string name = i ? "second" : "first";
            nodes.push_back(get("nodes" + index).requires_grad_(true));
            rgc.push_back(get("q" + index).requires_grad_(true));
            const auto part = std::make_shared<Part>(nodes.back());
            const auto instance = std::make_shared<Instance>(name);
            a.add_part(part, name);
            a.add_instance(instance, name);
            instance->m_part = part;
            instance->set_RGC_index(i);
            const auto surface = initialize_surfaces(get("elems" + index));
            surface->initialize(*part);
            part->m_surfaces.m_surface_elements["surface"] = {surface};
        }
        a.m_RGC_list_indexStart = {0, nodes[0].numel()};
        if (!self)
        {
            a.m_RGC_list_indexStart.push_back(nodes[0].numel() + nodes[1].numel());
        }
        const auto cross =
            self ? nullptr
                 : std::make_shared<ObservedContact<Contact>>("first", "second", "surface", "surface");
        const auto same = self ? std::make_shared<ObservedContact<ContactSelf>>("first", "surface") : nullptr;
        std::shared_ptr<ContactBase> load =
            self ? std::static_pointer_cast<ContactBase>(same) : std::static_pointer_cast<ContactBase>(cross);
        load->m_parameters = get("params").requires_grad_(true);
        load->m_pair_batch_size = 2;
        load->set_RGC_index(0);
        load->initialize(a);
        std::vector<torch::Tensor> masks;
        for (const auto &node : nodes)
        {
            masks.push_back(torch::zeros_like(node, torch::kBool));
        }
        load->set_required_DoFs(masks);
        for (const auto &mask : masks)
        {
            TORCH_CHECK(mask.all().item<bool>());
        }
        auto inputs = rgc;
        inputs.push_back(load->m_parameters);
        inputs.insert(inputs.end(), nodes.begin(), nodes.end());
        const auto energy = load->get_potential_energy(rgc);
        check("energy", energy);
        const auto gradient = torch::autograd::grad({energy}, inputs, {}, true, true, true);
        for (size_t j = 0; j < inputs.size(); ++j)
        {
            check("energy_grad" + std::to_string(j),
                  gradient[j].defined() ? gradient[j] : torch::zeros_like(inputs[j]));
        }
        const auto direction = torch::linspace(-.2, .7, rgc[0].numel()).reshape_as(rgc[0]);
        const auto hvp =
            torch::autograd::grad({(gradient[0] * direction).sum()}, {rgc[0]}, {}, true, false, true)[0];
        check("hvp", hvp.defined() ? hvp : torch::zeros_like(rgc[0]));
        const auto entries = load->get_stiffness(rgc);
        check("pairs", self ? same->pairs() : cross->pairs());
        check("fi", entries[0]);
        check("fv", entries[1]);
        check("ki", entries[2]);
        check("kv", entries[3]);
        if (entries[1].numel())
        {
            auto loss = entries[1].dot(torch::linspace(-.3, .7, entries[1].numel()));
            loss += .1 * entries[3].dot(torch::linspace(.8, -.6, entries[3].numel()));
            const auto grad = torch::autograd::grad({loss}, inputs, {}, true);
            for (size_t j = 0; j < inputs.size(); ++j)
            {
                check("response_grad" + std::to_string(j), grad[j]);
            }
        }
        const auto only = load->get_stiffness(rgc, true);
        check("fi", only[0]);
        check("fv", only[1]);
        const torch::NoGradGuard guard;
        check("energy", load->get_potential_energy(rgc));
        const auto plain = load->get_stiffness(rgc);
        check("fv", plain[1]);
        check("kv", plain[3]);
    }
} // namespace

int main(int p_argc, char **p_argv)
{
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    if (p_argc == 1)
    {
        model_test();
        return 0;
    }
    auto fixture = torch::jit::load(p_argv[1]);
    model_test(&fixture);
    for (int64_t i = 0; i < fixture.attr("count").toTensor().item<int64_t>(); ++i)
    {
        reference_test(fixture, i);
    }
}
