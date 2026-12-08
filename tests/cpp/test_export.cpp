#include "converters/inp.h"
#include "detail/numpy_archive.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/constraints/couple.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/contact.h"
#include "model/loads/contact_self.h"
#include "model/loads/moment.h"
#include "model/loads/pressure.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/single_dof_joint.h"
#include "model/loads/spring_rp_rp.h"
#include "model/loads/spring_rp_point.h"

#include <fstream>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    TORCH_CHECK(p_argc == 2);
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const std::filesystem::path dir(p_argv[1]);
    for (const int width : {4, 6, 8, 10, 15, 20})
    {
        const auto name = "C3D" + std::to_string(width);
        inp::FEA_INP deck;
        deck.read_inp(dir / "examples" / "element_test" / (name + ".inp"));
        inp_to_controller(deck)->export_inp(dir / (name + ".actual"), false);
    }
    inp::FEA_INP deck;
    deck.read_inp(dir / "mixed.inp");
    const auto controller = inp_to_controller(deck);
    const auto &a = controller->m_assembly;
    a->add_instance(std::make_shared<Instance>("part", torch::tensor({0., 0., 2.})), "second \xe5\x90\x8d");
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({1., 1., 1.})), "rp");
    a->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({2., 3., 4.})), "other");
    a->add_constraint(std::make_shared<Couple>("part", "tip", "rp"), "couple");
    a->add_boundary(std::make_shared<Boundary_Condition>("part", "base"), "base");
    a->add_boundary(std::make_shared<Boundary_Condition_RP>("rp", std::vector<int64_t>{3, 4, 5}), "rotation");
    a->add_load(std::make_shared<Concentrate_Force>("rp", std::vector<double>{3., 0., 0.}), "force");
    a->add_load(std::make_shared<Moment>("other", std::vector<double>{.5, 0., 0.}), "moment");
    a->add_load(std::make_shared<BodyForce>("part", "C3D4", std::vector<double>{0., -6., 0.}), "body");
    a->add_load(std::make_shared<Pressure>("part", "loaded", 4.), "pressure");
    a->add_load(std::make_shared<Penalty_DoF>("rp", 1, .2, 50.), "penalty");
    a->add_load(std::make_shared<Spring_RP_RP>("rp", "other", 2.), "pair");
    a->add_load(std::make_shared<Spring_RP_Point>("rp", std::vector<double>{2., 1., 1.}, 3.), "fixed");
    a->add_load(std::make_shared<Contact>("part", "second \xe5\x90\x8d", "loaded", "loaded"), "contact");
    a->add_load(std::make_shared<ContactSelf>("part", "loaded"), "self");
    a->add_load(std::make_shared<SingleDoFJoint>("rp", "other", torch::tensor({.3, .5, .7}),
                                                 torch::tensor({0., 0., 0., 0., 0., 1.}), 1.e5),
                "joint");
    const auto archive = torchfea::detail::load_npz(dir / "mixed-python.npz");
    const auto restored =
        std::dynamic_pointer_cast<FEAController>(Serializable::_deserialize(archive.at("data")));
    TORCH_CHECK(restored && restored->get_model_hash() == archive.at("model_hash").toStringRef());
    restored->save_model(dir / "mixed-cpp.npz", false);
    const auto path = dir / "mixed.actual";
    std::ofstream(path) << "existing job\n";
    bool rejected = false;
    try
    {
        controller->export_inp(path, false);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    std::ifstream old(path);
    std::string line;
    std::getline(old, line);
    TORCH_CHECK(rejected && line == "existing job");
    old.close();
    controller->export_inp(path, false, .1, 1.e-6, .1, 1000, true);
}
