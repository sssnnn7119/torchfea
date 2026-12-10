#include "controller.h"
#include "inp/inp.h"
#include "inp/mesh.h"
#include "inp/parse.h"
#include "solver/static/solver.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>

using namespace torchfea::inp;

namespace
{
    class CommaDecimal final : public std::numpunct<char>
    {
      protected:
        char do_decimal_point() const override
        {
            return ',';
        }
    };
}

int main(int p_argc, char **p_argv)
{
    TORCH_CHECK(p_argc >= 2);
    const auto directory = std::filesystem::path(p_argv[1]);
    const auto from_source = [&](const std::string &p_source) {
        const auto path = directory / "test-inp-input.inp";
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(path, std::ios::binary);
        file << p_source;
        file.close();
        return FeaInp::from_inp(path);
    };
    const auto model_text =
        "*Part, name=Block\n*Node, nset=first\n90,0,0,1\n30,1,0,0\n"
        "*Node, nset=second\n50,0,1,0\n10,0,0,0\n*Element, type=C3D4, elset=solid\n1001,10,30,50,90\n"
        "*Element, type=C3D4, elset=solid\n2001,10,30,50,90\n*Solid Section, material=Steel, elset=solid\n,\n"
        "*Surface, name=face, type=ELEMENT\n2001,S2\n*End Part\n*Material, name=Steel\n*Elastic\n1000,.3\n";
    auto deck = text::parse(model_text);
    TORCH_CHECK(deck.to_text() == model_text && deck.select<Part>().size() == 1);
    const Mesh part(deck.select<Part>().at(0)->m_content);
    TORCH_CHECK(part.node_set_labels("second").equal(torch::tensor({10, 50})));
    TORCH_CHECK(part.element_set_labels("solid").equal(torch::tensor({1001, 2001})));
    const auto file_deck = from_source(model_text);
    const auto controller = file_deck.to_controller();
    controller->m_solver = std::make_shared<torchfea::StaticImplicitSolver>();
    controller->initialize();
    const auto assembly = controller->m_assembly;
    const auto gc = torch::arange(12, c10::get_default_dtype_as_scalartype());
    TORCH_CHECK(controller->RGC2GC(controller->GC2RGC(gc)).equal(gc));
    const auto block = assembly->m_parts.at("Block");
    TORCH_CHECK(block->m_set_nodes.at("second").equal(torch::tensor({3, 2})));
    TORCH_CHECK(block->m_elems.at("C3D4")->m_material_element_indices.at("material-0").numel() == 2);
    TORCH_CHECK(block->m_surfaces["face"].at(0).first.item<int64_t>() == 2000);
    TORCH_CHECK(file_deck.to_controller(false)->m_assembly->m_instances.empty());
    const std::string source = "** keep\r\n*Step, name=one\r\n*Static\r\n.1,1\r\n*Cload\r\n1,1,4\r\n** "
                               "load\r\n*Exotic\r\nopaque data\r\n*End Step";
    deck = text::parse(source);
    auto *step = deck.select<Step>().at(0);
    step->m_content.select<ConcentratedLoad>().at(0)->m_values.at(0).m_magnitude = 9.;
    step->m_nlgeom = true;
    TORCH_CHECK(deck.to_text() ==
                "** keep\r\n*STEP, name=one, nlgeom=YES, inc=100\r\n*Static\r\n.1,1\r\n*CLOAD\r\n1, 1, "
                "9\r\n** load\r\n*Exotic\r\nopaque data\r\n*End Step");
    TORCH_CHECK(step->m_content.select<RawRecord>().at(0)->keyword() == "EXOTIC");
    deck = text::parse(
        "*Node\n1,<X>,0,0\n*Nset,nset=generated,generate\n1,9,2\n*Nset,nset=nested\ngenerated,2\n");
    TORCH_CHECK(deck.select<RawRecord>().at(0)->keyword() == "NODE");
    TORCH_CHECK(Mesh(deck).node_set_labels("nested").equal(torch::tensor({1, 2, 3, 5, 7, 9})));
    const auto comma_locale = std::locale(std::locale::classic(), new CommaDecimal);
    const auto previous_locale = std::locale::global(comma_locale);
    deck = text::parse("*Node\n1,+1.25D+2,-2.5d-1,5e-324\n");
    const bool locale_unchanged = std::locale() == comma_locale;
    std::locale::global(previous_locale);
    TORCH_CHECK(locale_unchanged);
    const auto nodes = deck.select<Nodes>().at(0);
    TORCH_CHECK(nodes);
    TORCH_CHECK(nodes->m_coordinates[0][0].item<double>() == 125.);
    TORCH_CHECK(nodes->m_coordinates[0][1].item<double>() == -.25);
    TORCH_CHECK(nodes->m_coordinates[0][2].item<double>() == std::numeric_limits<double>::denorm_min());
    deck = text::parse(
        "*Node\n1,inf,-INFINITY,+NaN\n2,-0,9007199254740993,nan(payload)\n3,0e9999,0e-9999,0\n");
    const auto special_nodes = deck.select<Nodes>().at(0);
    TORCH_CHECK(special_nodes);
    TORCH_CHECK(special_nodes->m_coordinates[0][0].item<double>() == std::numeric_limits<double>::infinity());
    TORCH_CHECK(special_nodes->m_coordinates[0][1].item<double>() == -std::numeric_limits<double>::infinity());
    TORCH_CHECK(std::isnan(special_nodes->m_coordinates[0][2].item<double>()));
    TORCH_CHECK(std::signbit(special_nodes->m_coordinates[1][0].item<double>()));
    TORCH_CHECK(special_nodes->m_coordinates[1][1].item<double>() == 9007199254740992.);
    TORCH_CHECK(std::isnan(special_nodes->m_coordinates[1][2].item<double>()));
    TORCH_CHECK(special_nodes->m_coordinates[2].equal(torch::zeros({3}, torch::kDouble)));
    for (const auto field : {"1.25x", "0x1p2", "1e309", "1e-999", "++1", "+-1", "--1", "1e+", "5e-324x",
                            "5e-324e", "5e-324e+", "nan(payload!)"})
    {
        deck = text::parse(std::string("*Node\n1,") + field + ",0,0\n");
        TORCH_CHECK(deck.select<RawRecord>().at(0)->keyword() == "NODE");
    }
    deck = RecordList{};
    deck.emplace<Surface>("a,b", "ELEMENT", std::vector<SurfaceEntry>{{"2", "S1"}});
    TORCH_CHECK(text::parse(deck.to_text()).select<Surface>().at(0)->m_name == "a,b");

    // The part header and its mesh have one owner. Renaming or moving a complete part
    // immediately changes both the rendered file and the next solver import.
    auto edited = text::parse(model_text);
    auto *edited_part = edited.select<Part>().at(0);
    edited_part->m_name = "Renamed";
    TORCH_CHECK(from_source(edited.to_text()).to_controller()->m_assembly->m_parts.contains("Renamed"));
    TORCH_CHECK(text::parse(edited.to_text()).select<Part>().at(0)->m_name == "Renamed");
    auto moved = std::move(edited.m_records.front());
    edited.m_records.erase(edited.m_records.begin());
    TORCH_CHECK(edited.select<Part>().empty() && edited.to_text().find("*End Part") == std::string::npos);
    edited.m_records.push_back(std::move(moved));
    TORCH_CHECK(from_source(edited.to_text()).to_controller()->m_assembly->m_parts.contains("Renamed"));

    const std::string blocks = "*Material, name=M\n*Density\n1\n*Unmodeled property\nabc\n"
                               "*Assembly, name=A\n*Instance, name=I, part=P\n*End Instance\n*End Assembly\n"
                               "*Step, name=S\n*Static\n.1, 1\n*End Step\n** keep\n"
                               "*Part, name=Unclosed";
    auto nested = text::parse(blocks);
    TORCH_CHECK(nested.to_text() == blocks && nested.m_records.size() == 4);
    const auto *material = nested.select<Material>().at(0);
    TORCH_CHECK(material->m_content.select<Density>().size() == 1);
    TORCH_CHECK(material->m_content.select<RawRecord>().at(0)->keyword() == "UNMODELED PROPERTY");
    const auto *assembly_block = nested.select<Assembly>().at(0);
    TORCH_CHECK(assembly_block->m_content.select<Instance>().size() == 1);
    TORCH_CHECK(assembly_block->m_content.select<Instance>().at(0)->m_end->keyword() == "END INSTANCE");
    TORCH_CHECK(assembly_block->m_end->keyword() == "END ASSEMBLY");
    TORCH_CHECK(!nested.select<Part>().at(0)->m_end);

    // Node labels must retain all 64 bits from text to the solver connectivity lookup.
    std::string wide_labels(model_text);
    for (size_t pos = wide_labels.find("90"); pos != std::string::npos; pos = wide_labels.find("90", pos + 16))
    {
        wide_labels.replace(pos, 2, "9007199254740993");
    }
    const auto wide_deck = text::parse(wide_labels);
    const Mesh wide_mesh(wide_deck.select<Part>().at(0)->m_content);
    TORCH_CHECK(wide_mesh.get_node_labels()[0].item<int64_t>() == 9007199254740993LL);
    TORCH_CHECK(from_source(wide_labels).to_controller()->m_assembly->m_parts.at("Block")->m_elems.contains("C3D4"));
    const auto malformed = text::parse("*Element,type=C3D4\n+-1,1,2,3,4\n");
    TORCH_CHECK(malformed.select<RawRecord>().at(0)->keyword() == "ELEMENT");

    for (int i = 2; i < p_argc; ++i)
    {
        const std::filesystem::path path(p_argv[i]);
        const auto input = FeaInp::from_inp(path);
        const auto output = std::filesystem::path(p_argv[1]) / "roundtrip-copy.inp";
        input.to_inp(output);
        std::ifstream expected(path, std::ios::binary);
        std::ifstream actual(output, std::ios::binary);
        TORCH_CHECK(std::equal(std::istreambuf_iterator<char>(expected), {},
                               std::istreambuf_iterator<char>(actual), {}),
                    path.string());
    }
}
