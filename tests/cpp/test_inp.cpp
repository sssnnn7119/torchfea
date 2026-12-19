#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"
#endif
#include "inp/inp.h"
#include "inp/mesh.h"
#include "inp/parse.h"
#include "part/elements/materials/neo_hookean.h"
#include "solver/static/solver.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>
#include <optional>
#include <utility>

using namespace torchfea::inp;

namespace
{
    /// Creates a document through the public file-reading entry point.
    ///
    /// @param[in] p_directory Build-owned output directory.
    /// @param[in] p_source INP source text.
    /// @return Parsed document with unchanged source records retained.
    FeaInp read_source(const std::filesystem::path &p_directory, const std::string &p_source)
    {
        const auto path = p_directory / "test-inp-input.inp";
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(path, std::ios::binary);
        file << p_source;
        file.close();
        return FeaInp::from_inp(path);
    }

    /// Configures the caller-owned solver and absolute targets after geometry and conditions import.
    ///
    /// @param[in,out] p_controller Model receiving a replacement solver and three work conditions.
    /// @param[in] p_options Static solver controls supplied by the caller.
    void configure_solver(torchfea::FEAController &p_controller, const torchfea::StaticOptions p_options)
    {
        auto solver = std::make_unique<torchfea::StaticImplicitSolver>(p_options);
        const auto &loads = p_controller.get_definition().get_loads();
        std::optional<std::string> parent;
        for (const auto &[name, pressure] :
             std::vector<std::pair<std::string, double>>{{"pressure", .01}, {"hold", .01}, {"release", 0.}})
        {
            torchfea::WorkCondition step{name, {}};
            for (const auto &[load_name, definition] : loads)
            {
                step.m_load_parameters.emplace(
                    load_name, std::make_shared<torchfea::PressureParameters>(torch::tensor(pressure, torch::kDouble)));
            }
            solver->add_step(std::move(step), parent);
            parent = name;
        }
        p_controller.set_solver(std::move(solver));
    }

    /// Verifies model import, caller-configured solving, job export and reference-point differentiation.
    ///
    /// @param[in] p_directory Build-owned output directory for generated input and exported jobs.
    /// @param[in] p_order Requested interpolation order of the imported tetrahedron.
    void check_reference_rotation(const std::filesystem::path &p_directory, const uint8_t p_order)
    {
        using namespace torchfea;
        const std::string source =
            "*Part,name=P\n*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,1\n"
            "*Element,type=C3D4,elset=solid\n10,1,2,3,4\n*Nset,nset=base,generate\n1,3,1\n"
            "*Nset,nset=tip\n4\n*Surface,type=ELEMENT,name=face\nsolid,S3\n"
            "*Solid Section,elset=solid,material=Rubber\n,\n*End Part\n"
            "*Material,name=Rubber\n*Hyperelastic,neo hooke\n.225,.444444\n"
            "*Assembly,name=A\n*Instance,name=ins,part=P\n*End Instance\n"
            "*Node\n1,1,0,1\n*Nset,nset=rp\n1\n*Surface,type=NODE,name=head\nins.tip,1.\n"
            "*Coupling,constraint name=rigid,ref node=rp,surface=head\n*Kinematic\n1,3\n*End Assembly\n"
            "*Boundary\nins.base,1,3\nrp,1,4\nrp,6,6\n"
            "*Step,name=pressure,nlgeom=YES,inc=2\n*Static\n.5,1,1e-6,.5\n"
            "*Dsload\nins.face,P,.01\n*End Step\n"
            "*Step,name=hold,nlgeom=YES,inc=1\n*Static\n1,1,1e-6,1\n*End Step\n"
            "*Step,name=release,nlgeom=YES,inc=1\n*Static\n1,1,1e-6,1\n*Dsload,op=NEW\n*End Step\n";
        StaticOptions options;
        options.m_tolerance = 1e-12;
        const auto controller = read_source(p_directory, source).to_controller();
        auto &part_def = controller->get_definition().get_parts().at("P");
        auto mesh = std::make_shared<PartDefinition>(*part_def);
        mesh->m_order = p_order;
        controller->get_definition().set_part(std::move(mesh), "P");
        TORCH_CHECK(controller->get_solver().get_step_names().empty());
        configure_solver(*controller, options);
        TORCH_CHECK(!controller->has_assembly());
        const auto unsolved_path = p_directory / "unsolved-job.inp";
        FeaInp::from_controller(*controller).to_inp(unsolved_path);
        TORCH_CHECK(!controller->has_assembly());
        const auto unsolved = FeaInp::from_inp(unsolved_path).to_controller();
        TORCH_CHECK(unsolved->get_definition().get_parts().contains("P"));
        const auto &exported = *unsolved->get_definition().get_parts().at("P");
        TORCH_CHECK(exported.get_elements().contains(p_order == 1 ? "C3D4" : "C3D10"));
        TORCH_CHECK(exported.get_node_sets().at("base").size() == (p_order == 1 ? 3 : 6));
        const auto results = controller->solve();
        const auto design = controller->get_assembly().get_part("P").get_parameters().m_nodes;
        TORCH_CHECK(design.size(0) == 4 && controller->get_assembly().get_part("P").get_nodes().equal(design));
        TORCH_CHECK(results.size() == 3);
        for (const auto &result : results)
        {
            TORCH_CHECK(result.m_converged && result.m_gc.numel() == (p_order == 1 ? 1 : 10));
        }
        // Save the original mesh, boundary conditions and coupling even after quadratic promotion.
        const auto model_path = p_directory / "coupled.tfea";
        controller->save_model(model_path);
        const auto loaded = FEAController::load_model(model_path);
        TORCH_CHECK(!loaded->has_assembly() && loaded->get_solver().get_results().empty());
        const auto &part = *loaded->get_definition().get_parts().at("P");
        TORCH_CHECK(part.m_order == p_order && part.m_parameters.m_nodes.equal(design));
        TORCH_CHECK(part.get_elements().contains("C3D4") && part.get_node_sets() == part_def->get_node_sets());
        TORCH_CHECK(part.get_surfaces().size() == part_def->get_surfaces().size());
#ifdef TORCHFEA_ENABLE_SENSITIVITY
        // Restore each equilibrium from disk before initializing the loaded controller.
        StaticSensitivityAnalyzer analyzer(loaded->get_definition());
        for (const auto &result : results)
        {
            const auto path = p_directory / (result.m_work_condition.m_name + ".tres");
            result.save(path);
            analyzer.add_result(StaticResult::load(path));
        }

        // The quadratic solve can take a final damped Newton step on the hold increment.
        const double hold_tolerance = p_order == 1 ? 1e-12 : 1e-8;
        TORCH_CHECK(torch::allclose(results[0].m_gc, results[1].m_gc, 1e-10, hold_tolerance));
        TORCH_CHECK(results[2].m_gc.abs().max().item<double>() < 1e-10);
        const auto exported_path = p_directory / "exported-job.inp";
        FeaInp::from_controller(*controller).to_inp(exported_path);
        const auto restored = FeaInp::from_inp(exported_path).to_controller();
        TORCH_CHECK(restored->get_solver().get_step_names().empty());
        configure_solver(*restored, options);
        const auto imported_results = restored->solve();
        TORCH_CHECK(imported_results.size() == results.size());
        for (size_t index = 0; index < results.size(); ++index)
        {
            TORCH_CHECK(imported_results[index].m_converged);
            TORCH_CHECK(torch::allclose(imported_results[index].m_gc, results[index].m_gc, 1e-8, 1e-10));
        }

        /// Reads the reference-point y rotation in full coordinates.
        ///
        /// @param[in] p_assembly Prepared assembly defining the point's full-coordinate range.
        /// @param[in] p_gc Reduced displacements for the converged state.
        /// @return Scalar reference-point y rotation in radians.
        const auto rotation = [](const torchfea::Assembly &p_assembly, const torch::Tensor &p_gc)
        { return p_assembly.gc_to_rgc(p_gc)[p_assembly.get_rgc_slice("rp").first + 4]; };
        /// @param[in,out] p_definition Independent definition receiving the solved coordinates and their graph.
        /// @param[in] p_nodes Original corner coordinates before midside interpolation.
        const auto set_nodes = [](AssemblyDefinition &p_definition, const torch::Tensor &p_nodes)
        { p_definition.set_part_parameters("P", PartParameters(p_nodes)); };
        TORCH_CHECK(!results.front().m_gc.requires_grad() && !design.requires_grad());
        const auto gradient = analyzer.get_sensitivity({"pressure"}, design, set_nodes,
                                                       [&](const auto &p_states)
                                                       {
                                                           const auto &state = p_states.at("pressure");
                                                           return rotation(state.apply(), state.m_gc);
                                                       });
        const auto original_nodes = controller->get_assembly().get_part("P").get_nodes();
        TORCH_CHECK(!gradient.requires_grad() && !original_nodes.requires_grad());
        TORCH_CHECK(torch::equal(original_nodes, design));
        TORCH_CHECK(gradient.sizes() == design.sizes() && gradient.isfinite().all().item<bool>());
        TORCH_CHECK(gradient.abs().max().item<double>() > 1e-5);
        const auto load = controller->get_definition().get_loads().begin()->first;
        const auto jacobian_gradient =
            analyzer.get_jacobian_sensitivity({"hold"}, {load}, design, set_nodes, [&](const auto &p_states)
                                              { return p_states.at("hold").m_jacobian.at(load).square().sum(); });
        TORCH_CHECK(!loaded->has_assembly() && loaded->get_solver().get_results().empty());
        const auto repeated = loaded->solve();
        TORCH_CHECK(repeated.size() == results.size());
        for (size_t i = 0; i < repeated.size(); ++i)
        {
            TORCH_CHECK(repeated[i].m_converged && torch::allclose(repeated[i].m_gc, results[i].m_gc, 1e-8, 1e-10));
        }

        TORCH_CHECK(jacobian_gradient.sizes() == design.sizes());
        controller->get_assembly().prepare();
        TORCH_CHECK(controller->get_assembly().get_part("P").m_nodes.size(0) == (p_order == 1 ? 4 : 10));
        TORCH_CHECK(!controller->get_assembly().get_instance("ins").get_nodes().requires_grad());
        TORCH_CHECK(jacobian_gradient.abs().max().item<double>() > 1e-5);
        const auto direction = torch::arange(12, torch::kDouble).cos().reshape({4, 3});

        /// Re-solves a perturbed geometry for an independent directional-difference reference.
        ///
        /// @param[in] p_delta Signed amplitude of the coordinate perturbation.
        /// @return Reference rotation and squared load Jacobian norm after a fresh solve.
        const auto evaluate = [&](const double p_delta)
        {
            set_nodes(controller->get_definition(), design.detach() + p_delta * direction);
            controller->initialize();
            const auto states = controller->solve();
            TORCH_CHECK(states.front().m_converged);
            const StaticSensitivityAnalyzer perturbed(controller->get_definition(), states);
            const auto jacobian = perturbed.get_jacobian({"hold"}, {load}).at("hold").at(load);
            TORCH_CHECK(jacobian.size(0) == states[1].m_gc.numel() && jacobian.size(1) == 1);
            controller->get_assembly().prepare();
            return std::pair{rotation(controller->get_assembly(), states.front().m_gc).item<double>(),
                             jacobian.square().sum().item<double>()};
        };
        constexpr double difference_step = 1e-5;
        const auto high = evaluate(difference_step);
        const auto low = evaluate(-difference_step);
        const auto difference = (high.first - low.first) / (2 * difference_step);
        const auto jacobian_difference = (high.second - low.second) / (2 * difference_step);
        TORCH_CHECK(std::abs((gradient * direction).sum().item<double>() - difference) < 1e-7);
        const auto predicted = (jacobian_gradient * direction).sum().item<double>();
        TORCH_CHECK(std::abs(predicted - jacobian_difference) < 1e-6 * (1 + std::abs(jacobian_difference)),
                    "Jacobian sensitivity ", predicted, " vs ", jacobian_difference);
#endif
        for (const auto &replacement : {std::string("*Cload\nins.tip,1,.1\n"), std::string("*Cload\nrp,7,.1\n"),
                                        std::string("*Boundary\nins.base,1,1,.1\n")})
        {
            auto invalid = source;
            invalid.insert(invalid.find("*Dsload\n"), replacement);
            bool rejected = false;
            try
            {
                read_source(p_directory, invalid).to_controller();
            }
            catch (const std::exception &)
            {
                rejected = true;
            }
            TORCH_CHECK(rejected);
        }
    }

    /// Verifies placed shared instances, assembly sets and element-surface condition conversion.
    ///
    /// @param[in] p_directory Build-owned directory for generated source and exported jobs.
    void check_placements(const std::filesystem::path &p_directory)
    {
        const std::string source =
            "*Part,name=P\n*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,1\n"
            "*Element,type=C3D4,elset=solid\n10,1,2,3,4\n"
            "*Solid Section,elset=solid,material=M\n,\n*End Part\n"
            "*Material,name=M\n*Elastic\n1000,.3\n"
            "*Assembly,name=A\n*Instance,name=first,part=P\n1,2,3\n0,0,0,0,0,1,90\n*End Instance\n"
            "*Instance,name=second,part=P\n-1,1,2\n1,0,0,1,1,0,180\n*End Instance\n"
            "*Node\n99,0,0,2\n*Nset,nset=point\n99\n"
            "*Nset,nset=fixed,instance=first,generate\n1,1,1\n*Nset,nset=nested\nfixed\n"
            "*Elset,elset=generated,instance=second,generate\n10,10,1\n*Elset,elset=both\nfirst.solid,generated\n"
            "*Surface,type=ELEMENT,name=faces\nboth,S3\n"
            "*Coupling,constraint name=rigid,ref node=point,surface=faces\n*Kinematic\n1,3\n*End Assembly\n"
            "*Boundary\nnested,1,3\n*Step,name=ignored,perturbation\n*Dynamic\n.1,1\n"
            "*Dsload\nfaces,P,.02\n*End Step\n";
        const auto controller = read_source(p_directory, source).to_controller();
        const auto &definition = controller->get_definition();
        TORCH_CHECK(definition.get_instances().size() == 2);
        TORCH_CHECK(definition.get_constraints().size() == 2 && definition.get_loads().size() == 2);
        TORCH_CHECK(definition.get_boundaries().size() == 3 && definition.get_reference_points().contains("point"));
        TORCH_CHECK(controller->get_solver().get_step_names().empty());
        auto &assembly = controller->initialize();
        assembly.prepare();
        TORCH_CHECK(assembly.get_instance("first").get_parent().lock().get() == &assembly);
        TORCH_CHECK(assembly.get_reference_point("point").get_parent().lock().get() == &assembly);
        TORCH_CHECK(&assembly.get_instance("first").get_part() == &assembly.get_part("P"));
        const auto &snapshot = assembly.get_definition();
        TORCH_CHECK(snapshot.get_model_hash() == definition.get_model_hash());
        TORCH_CHECK(&assembly.get_reference_point("point").get_definition() ==
                    snapshot.get_reference_points().at("point").get());
        for (const auto &[name, inputs] : snapshot.get_loads())
        {
            const auto &load = assembly.get_load(name);
            TORCH_CHECK(load.get_parent().lock().get() == &assembly);
            TORCH_CHECK(&load.get_definition() == inputs.get() && inputs != definition.get_loads().at(name));
        }
        for (const auto &[name, inputs] : snapshot.get_constraints())
        {
            const auto &constraint = assembly.get_constraint(name);
            TORCH_CHECK(constraint.get_parent().lock().get() == &assembly);
            TORCH_CHECK(&constraint.get_definition() == inputs.get() &&
                        inputs != definition.get_constraints().at(name));
        }
        for (const auto &[name, inputs] : snapshot.get_boundaries())
        {
            const auto &boundary = assembly.get_boundary(name);
            TORCH_CHECK(boundary.get_parent().lock().get() == &assembly);
            TORCH_CHECK(&boundary.get_definition() == inputs.get() && inputs != definition.get_boundaries().at(name));
        }
        TORCH_CHECK(torch::allclose(assembly.get_instance("first").get_nodes()[0],
                                    torch::tensor({-2., 1., 3.}, torch::kDouble), 1e-10, 1e-12));
        TORCH_CHECK(torch::allclose(assembly.get_instance("second").get_nodes()[0],
                                    torch::tensor({3., 1., -2.}, torch::kDouble), 1e-10, 1e-12));
        TORCH_CHECK(assembly.get_instance("first").get_shared_part() ==
                    assembly.get_instance("second").get_shared_part());
        configure_solver(*controller, {});
        const auto path = p_directory / "placed-job.inp";
        FeaInp::from_controller(*controller).to_inp(path);
        const auto restored = FeaInp::from_inp(path).to_controller();
        auto &restored_assembly = restored->initialize();
        restored_assembly.prepare();
        for (const auto name : {"first", "second"})
        {
            TORCH_CHECK(torch::allclose(assembly.get_instance(name).get_nodes(),
                                        restored_assembly.get_instance(name).get_nodes(), 1e-10, 1e-12));
        }
        TORCH_CHECK(restored_assembly.get_definition().get_constraints().size() == 2);
        TORCH_CHECK(restored_assembly.get_definition().get_loads().size() == 2);
    }

    class CommaDecimal final : public std::numpunct<char>
    {
    protected:
        /// Uses a comma to exercise locale-independent Abaqus number parsing.
        ///
        /// @return Comma decimal separator.
        char do_decimal_point() const override { return ','; }
    };
} // namespace

/// Verifies INP round trips, typed edits, mesh labels and native part conversion.
///
/// @param[in] p_argc Number of command-line arguments.
/// @param[in] p_argv Output directory followed by optional input decks to round-trip.
/// @return Zero after all parsing and import checks succeed.
int main(const int p_argc, char **p_argv)
{
    TORCH_CHECK(p_argc >= 2);
    const auto directory = std::filesystem::path(p_argv[1]);
    std::filesystem::create_directories(directory);
    check_reference_rotation(directory, 1);
    check_reference_rotation(directory, 2);
    check_placements(directory);
    const auto model_text =
        "*Part, name=Block\n*Node, nset=first\n90,0,0,1\n30,1,0,0\n"
        "*Node, nset=second\n50,0,1,0\n10,0,0,0\n*Element, type=C3D4, elset=solid\n1001,10,30,50,90\n"
        "*Element, type=C3D4, elset=solid\n2001,10,30,50,90\n*Solid Section, material=Steel, elset=solid\n,\n"
        "*Surface, name=face, type=ELEMENT\n2001,S2\n*Surface, name=face, type=ELEMENT\n1001,S1\n*End Part\n*Material, "
        "name=Steel\n*Elastic\n1000,.3\n";
    auto deck = text::parse(model_text);
    TORCH_CHECK(deck.to_text() == model_text && deck.select<Part>().size() == 1);
    const Mesh part(deck.select<Part>().at(0)->m_content);
    TORCH_CHECK(part.get_node_set_labels("second") == std::vector<int64_t>({10, 50}));
    TORCH_CHECK(part.get_element_set_labels("solid") == std::vector<int64_t>({1001, 2001}));
    const auto file_deck = read_source(directory, model_text);
    const auto multi_part = read_source(
        directory, std::string("*Part,name=Unused\n*End Part\n") + model_text +
                       "*Assembly,name=A\n*Instance,name=unused,part=Missing\n*End Instance\n*End Assembly\n");
    auto selected = multi_part.to_part("Block");
    TORCH_CHECK(selected.get_node_sets().at("second") == std::vector<int64_t>({3, 2}));
    TORCH_CHECK(selected.get_elements().at("C3D4")->get_materials().at("material_0"));
    const auto &groups = selected.get_surfaces().at("face")->m_groups;
    TORCH_CHECK(groups.size() == 2 && groups[1].m_element_name == "C3D4");
    TORCH_CHECK(groups[1].m_element_indices == std::vector<int64_t>({0}) && groups[1].m_face == 0);
    selected.m_order = 2;
    TORCH_CHECK(multi_part.to_part("Block").m_order == 1);
    bool unknown_part = false;
    try
    {
        file_deck.to_part("Missing");
    }
    catch (const std::out_of_range &error)
    {
        unknown_part = std::string(error.what()).find("Missing") != std::string::npos;
    }
    TORCH_CHECK(unknown_part);
    const auto controller = file_deck.to_controller();
    auto &model = controller->initialize();
    model.prepare();
    const auto gc = torch::arange(12, torch::kDouble);
    TORCH_CHECK(model.gc_to_rgc(gc).equal(gc));
    const auto &block = model.get_part("Block").get_definition();
    TORCH_CHECK(selected.m_parameters.m_nodes.equal(block.m_parameters.m_nodes));
    TORCH_CHECK(selected.get_surfaces().at("face")->m_groups == block.get_surfaces().at("face")->m_groups);
    TORCH_CHECK(block.get_node_sets().at("second") == std::vector<int64_t>({3, 2}));
    TORCH_CHECK(block.get_elements().at("C3D4")->m_elems.size() == 2);
    TORCH_CHECK(block.get_surfaces().at("face")->m_groups.at(0).m_element_indices == std::vector<int64_t>({1}));
    TORCH_CHECK(block.get_surfaces().at("face")->m_groups.at(0).m_face == 1);
    TORCH_CHECK(block.get_elements().at("C3D4")->m_elems.front() == std::vector<int64_t>({3, 1, 2, 0}));
    const auto unplaced = file_deck.to_controller(false);
    auto &assembly = unplaced->initialize();
    assembly.prepare();
    TORCH_CHECK(&unplaced->get_assembly() == &assembly && assembly.get_definition().get_instances().empty());
    const auto &unplaced_part = assembly.get_part("Block");
    TORCH_CHECK(unplaced_part.get_nodes().size(0) == 4);
    const auto unplaced_path = directory / "unplaced-part.inp";
    FeaInp::from_controller(*unplaced).to_inp(unplaced_path);
    const auto restored_unplaced = FeaInp::from_inp(unplaced_path).to_controller(false);
    TORCH_CHECK(restored_unplaced->initialize().get_part("Block").get_nodes().equal(unplaced_part.get_nodes()));
    const auto original_section = "*Solid Section, material=Steel, elset=solid\n,\n";
    auto partitioned = std::string(model_text);
    partitioned.replace(partitioned.find(original_section), std::string(original_section).size(),
                        "*Elset,elset=left\n1001\n*Elset,elset=right\n2001\n"
                        "*Solid Section,material=Steel,elset=left\n,\n"
                        "*Solid Section,material=Rubber,elset=right\n,\n");
    partitioned += "*Material,name=Rubber\n*Hyperelastic,neo hooke\n.225,.444444\n";
    const auto partitioned_controller = read_source(directory, partitioned).to_controller(false);
    const auto &partitioned_definition = *partitioned_controller->get_definition().get_parts().at("Block");
    TORCH_CHECK(partitioned_definition.get_elements().size() == 2);
    const auto &selection = partitioned_definition.get_surfaces().at("face")->m_groups.at(0);
    TORCH_CHECK(selection.m_element_name == "C3D4:1" && selection.m_element_indices == std::vector<int64_t>({0}));
    const auto &rubber = dynamic_cast<const torchfea::NeoHookeanDefinition &>(
        *partitioned_definition.get_elements().at("C3D4:1")->get_materials().at("material_0"));
    TORCH_CHECK(std::abs(rubber.m_parameters.m_mu.item<double>() - .45) < 1e-14);
    TORCH_CHECK(std::abs(rubber.m_parameters.m_kappa.item<double>() - 2 / .444444) < 1e-14);
    for (const auto invalid_section :
         {"*Solid Section,material=Steel,elset=missing\n,\n", "*Solid Section,material=Missing,elset=solid\n,\n",
          "*Solid Section,material=Steel,elset=solid\n,\n*Solid Section,material=Steel,elset=solid\n,\n",
          "*Elset,elset=cycle1\ncycle2\n*Elset,elset=cycle2\ncycle1\n*Solid "
          "Section,material=Steel,elset=cycle1\n,\n",
          "*Elset,elset=partial\n1001\n*Solid Section,material=Steel,elset=partial\n,\n"})
    {
        auto invalid = std::string(model_text);
        invalid.replace(invalid.find(original_section), std::string(original_section).size(), invalid_section);
        bool rejected = false;
        try
        {
            read_source(directory, invalid).to_controller(false);
        }
        catch (const std::exception &)
        {
            rejected = true;
        }
        TORCH_CHECK(rejected);
    }
    // Header-only options survive both verbatim round trips and edits to typed data rows.
    const std::string boundary_source = "*Boundary, OP=\"NEW\",\r\n amplitude=\"a,b\", fixed\r\nbase,1,3,0\r\n";
    auto boundary_deck = text::parse(boundary_source);
    auto &boundary = *boundary_deck.select<Boundary>().at(0);
    TORCH_CHECK(boundary.get_extra_option("op") == "NEW");
    TORCH_CHECK(boundary.get_extra_option("amplitude") == "a,b");
    TORCH_CHECK(boundary.get_extra_option("fixed") == "" && !boundary.get_extra_option("absent"));
    TORCH_CHECK(boundary_deck.to_text() == boundary_source);
    boundary.m_values.at(0).m_value = 2.;
    const auto edited_boundary = text::parse(boundary_deck.to_text());
    TORCH_CHECK(edited_boundary.select<Boundary>().at(0)->get_extra_option("op") == "NEW");

    const std::string source = "** keep\r\n*Step, name=one\r\n*Static\r\n.1,1\r\n*Cload\r\n1,1,4\r\n** "
                               "load\r\n*Exotic\r\nopaque data\r\n*End Step";
    deck = text::parse(source);
    auto *step = deck.select<Step>().at(0);
    step->m_content.select<ConcentratedLoad>().at(0)->m_values.at(0).m_magnitude = 9.;
    step->m_nlgeom = true;
    TORCH_CHECK(deck.to_text() ==
                "** keep\r\n*STEP, name=one, nlgeom=YES, inc=100\r\n*Static\r\n.1,1\r\n*CLOAD\r\n1, 1, "
                "9\r\n** load\r\n*Exotic\r\nopaque data\r\n*End Step");
    TORCH_CHECK(step->m_content.select<RawRecord>().at(0)->get_keyword() == "EXOTIC");
    deck = text::parse("*Node\n1,<X>,0,0\n*Nset,nset=generated,generate\n1,9,2\n*Nset,nset=nested\ngenerated,2\n");
    TORCH_CHECK(deck.select<RawRecord>().at(0)->get_keyword() == "NODE");
    TORCH_CHECK(Mesh(deck).get_node_set_labels("nested") == std::vector<int64_t>({1, 2, 3, 5, 7, 9}));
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
    deck = text::parse("*Node\n1,inf,-INFINITY,+NaN\n2,-0,9007199254740993,nan(payload)\n3,0e9999,0e-9999,0\n");
    const auto special_nodes = deck.select<Nodes>().at(0);
    TORCH_CHECK(special_nodes);
    TORCH_CHECK(special_nodes->m_coordinates[0][0].item<double>() == std::numeric_limits<double>::infinity());
    TORCH_CHECK(special_nodes->m_coordinates[0][1].item<double>() == -std::numeric_limits<double>::infinity());
    TORCH_CHECK(std::isnan(special_nodes->m_coordinates[0][2].item<double>()));
    TORCH_CHECK(std::signbit(special_nodes->m_coordinates[1][0].item<double>()));
    TORCH_CHECK(special_nodes->m_coordinates[1][1].item<double>() == 9007199254740992.);
    TORCH_CHECK(std::isnan(special_nodes->m_coordinates[1][2].item<double>()));
    TORCH_CHECK(special_nodes->m_coordinates[2].equal(torch::zeros({3}, torch::kDouble)));
    for (const auto field : {"1.25x", "0x1p2", "1e309", "1e-999", "++1", "+-1", "--1", "1e+", "5e-324x", "5e-324e",
                             "5e-324e+", "nan(payload!)"})
    {
        deck = text::parse(std::string("*Node\n1,") + field + ",0,0\n");
        TORCH_CHECK(deck.select<RawRecord>().at(0)->get_keyword() == "NODE");
    }
    deck = RecordList{};
    deck.emplace<Surface>("a,b", "ELEMENT", std::vector<SurfaceEntry>{{"2", "S1"}});
    TORCH_CHECK(text::parse(deck.to_text()).select<Surface>().at(0)->m_name == "a,b");

    // The part header and its mesh have one owner. Renaming or moving a complete part
    // immediately changes both the rendered file and the next solver import.
    auto edited = text::parse(model_text);
    auto *edited_part = edited.select<Part>().at(0);
    edited_part->m_name = "Renamed";
    TORCH_CHECK(read_source(directory, edited.to_text())
                    .to_controller()
                    ->initialize()
                    .get_part("Renamed")
                    .get_nodes()
                    .size(0) == 4);
    TORCH_CHECK(text::parse(edited.to_text()).select<Part>().at(0)->m_name == "Renamed");
    auto moved = std::move(edited.m_records.front());
    edited.m_records.erase(edited.m_records.begin());
    TORCH_CHECK(edited.select<Part>().empty() && edited.to_text().find("*End Part") == std::string::npos);
    edited.m_records.push_back(std::move(moved));
    TORCH_CHECK(read_source(directory, edited.to_text())
                    .to_controller()
                    ->initialize()
                    .get_part("Renamed")
                    .get_nodes()
                    .size(0) == 4);

    const std::string blocks = "*Material, name=M\n*Density\n1\n*Unmodeled property\nabc\n"
                               "*Assembly, name=A\n*Instance, name=I, part=P\n*End Instance\n*End Assembly\n"
                               "*Step, name=S\n*Static\n.1, 1\n*End Step\n** keep\n"
                               "*Part, name=Unclosed";
    auto nested = text::parse(blocks);
    TORCH_CHECK(nested.to_text() == blocks && nested.m_records.size() == 4);
    const auto *material = nested.select<Material>().at(0);
    TORCH_CHECK(material->m_content.select<Density>().size() == 1);
    TORCH_CHECK(material->m_content.select<RawRecord>().at(0)->get_keyword() == "UNMODELED PROPERTY");
    const auto *assembly_block = nested.select<Assembly>().at(0);
    TORCH_CHECK(assembly_block->m_content.select<Instance>().size() == 1);
    TORCH_CHECK(assembly_block->m_content.select<Instance>().at(0)->m_end->get_keyword() == "END INSTANCE");
    TORCH_CHECK(assembly_block->m_end->get_keyword() == "END ASSEMBLY");
    TORCH_CHECK(!nested.select<Part>().at(0)->m_end);

    // Node labels must retain all 64 bits from text to the solver connectivity lookup.
    std::string wide_labels(model_text);
    for (size_t pos = wide_labels.find("90"); pos != std::string::npos; pos = wide_labels.find("90", pos + 16))
    {
        wide_labels.replace(pos, 2, "9007199254740993");
    }
    const auto wide_deck = text::parse(wide_labels);
    const Mesh wide_mesh(wide_deck.select<Part>().at(0)->m_content);
    TORCH_CHECK(wide_mesh.get_node_labels()[0] == 9007199254740993LL);
    TORCH_CHECK(read_source(directory, wide_labels)
                    .to_controller()
                    ->initialize()
                    .get_part("Block")
                    .get_definition()
                    .get_elements()
                    .contains("C3D4"));
    const auto malformed = text::parse("*Element,type=C3D4\n+-1,1,2,3,4\n");
    TORCH_CHECK(malformed.select<RawRecord>().at(0)->get_keyword() == "ELEMENT");

    for (int i = 2; i < p_argc; ++i)
    {
        const std::filesystem::path path(p_argv[i]);
        const auto input = FeaInp::from_inp(path);
        if (path.filename() == "pressure_c3d4.inp")
        {
            const auto imported = input.to_controller(false);
            const auto &model = imported->initialize().get_part("final_model");
            TORCH_CHECK(model.get_nodes().size(0) == 20723);
            TORCH_CHECK(model.get_definition().get_elements().at("C3D4")->m_elems.size() == 94240);
            TORCH_CHECK(model.get_definition().get_surfaces().at("surface_1_All")->m_groups.size() == 4);
        }
        const auto output = std::filesystem::path(p_argv[1]) / "roundtrip-copy.inp";
        input.to_inp(output);
        std::ifstream expected(path, std::ios::binary);
        std::ifstream actual(output, std::ios::binary);
        TORCH_CHECK(
            std::equal(std::istreambuf_iterator<char>(expected), {}, std::istreambuf_iterator<char>(actual), {}),
            path.string());
    }
}
