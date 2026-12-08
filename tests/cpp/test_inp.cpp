#include "converters/inp.h"
#include "solver/static/solver.h"

#include <fstream>
#include <iterator>

using namespace torchfea::inp;

int main(int p_argc, char **p_argv)
{
    const auto model_text =
        "*Part, name=Block\n*Node, nset=first\n90,0,0,1\n30,1,0,0\n"
        "*Node, nset=second\n50,0,1,0\n10,0,0,0\n*Element, type=C3D4, elset=solid\n1001,10,30,50,90\n"
        "*Element, type=C3D4, elset=solid\n2001,10,30,50,90\n*Solid Section, material=Steel, elset=solid\n,\n"
        "*Surface, name=face, type=ELEMENT\n2001,S2\n*End Part\n*Material, name=Steel\n*Elastic\n1000,.3\n";
    auto deck = FEA_INP::from_text(model_text);
    TORCH_CHECK(deck.to_text() == model_text && deck.m_part.size() == 1);
    const auto &part = deck.m_part[0];
    TORCH_CHECK(part.node_set_labels("second").equal(torch::tensor({10, 50})));
    TORCH_CHECK(part.element_set_labels("solid").equal(torch::tensor({1001, 2001})));
    const auto controller = torchfea::inp_to_controller(deck);
    controller->m_solver = std::make_shared<torchfea::StaticImplicitSolver>();
    controller->initialize();
    const auto assembly = controller->m_assembly;
    const auto gc = torch::arange(12, c10::get_default_dtype_as_scalartype());
    TORCH_CHECK(controller->RGC2GC(controller->GC2RGC(gc)).equal(gc));
    const auto block = assembly->m_parts.at("Block");
    TORCH_CHECK(block->m_set_nodes.at("second").equal(torch::tensor({3, 2})));
    TORCH_CHECK(block->m_elems.at("C3D4")->m_material_element_indices.at("material-0").numel() == 2);
    TORCH_CHECK(block->m_surfaces["face"].at(0).first.item<int64_t>() == 2000);
    TORCH_CHECK(torchfea::inp_to_controller(deck, false)->m_assembly->m_instances.empty());
    const std::string source = "** keep\r\n*Step, name=one\r\n*Static\r\n.1,1\r\n*Cload\r\n1,1,4\r\n** "
                               "load\r\n*Exotic\r\nopaque data\r\n*End Step";
    deck.read_text(source);
    deck.m_steps.at(0).m_concentrated_loads.at(0)->m_values.at(0).m_magnitude = 9.;
    deck.m_steps.at(0).m_definition->m_nlgeom = true;
    TORCH_CHECK(deck.to_text() ==
                "** keep\r\n*STEP, name=one, nlgeom=YES, inc=100\r\n*Static\r\n.1,1\r\n*CLOAD\r\n1, 1, "
                "9\r\n** load\r\n*Exotic\r\nopaque data\r\n*End Step");
    TORCH_CHECK(std::dynamic_pointer_cast<RawRecord>(deck.find("exotic").at(0)));
    deck = FEA_INP::from_text(
        "*Node\n1,<X>,0,0\n*Nset,nset=generated,generate\n1,9,2\n*Nset,nset=nested\ngenerated,2\n");
    TORCH_CHECK(std::dynamic_pointer_cast<RawRecord>(deck.find("node").at(0)));
    TORCH_CHECK(deck.m_mesh.node_set_labels("nested").equal(torch::tensor({1, 2, 3, 5, 7, 9})));
    deck = FEA_INP{};
    deck.m_records.push_back(
        std::make_shared<Surface>("a,b", "ELEMENT", std::vector<SurfaceEntry>{{"2", "S1"}}));
    deck.refresh_views();
    TORCH_CHECK(FEA_INP::from_text(deck.to_text()).m_mesh.m_surfaces.at(0)->m_name == "a,b");

    for (int i = 2; i < p_argc; ++i)
    {
        const std::filesystem::path path(p_argv[i]);
        deck.read_inp(path);
        const auto output = std::filesystem::path(p_argv[1]) / "roundtrip-copy.inp";
        deck.write_inp(output);
        std::ifstream expected(path, std::ios::binary);
        std::ifstream actual(output, std::ios::binary);
        TORCH_CHECK(std::equal(std::istreambuf_iterator<char>(expected), {},
                               std::istreambuf_iterator<char>(actual), {}),
                    path.string());
    }
}
