#include "compat/legacy_model.h"

#include "assembly/loads/pressure.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"

namespace
{
    /// @param[in] p_path File that must be rejected by the importer.
    void check_rejected(const std::filesystem::path &p_path)
    {
        try
        {
            torchfea::compat::load_legacy_model(p_path);
        }
        catch (const std::exception &)
        {
            return;
        }
        TORCH_CHECK(false, "Accepted an invalid legacy model: ", p_path);
    }

    /// Restores the converted model and its solver from one archive.
    ///
    /// @param[in] p_input Legacy NumPy archive.
    /// @param[in] p_output Model path in the test output directory.
    /// @return Controller with the original step restored.
    std::shared_ptr<torchfea::FEAController> convert_and_reload(const std::filesystem::path &p_input,
                                                                const std::filesystem::path &p_output)
    {
        const auto source = torchfea::compat::load_legacy_model(p_input, {torch::kCPU});
        TORCH_CHECK(!source->has_assembly());
        source->save_model(p_output);
        const auto model = torchfea::FEAController::load_model(p_output);
        TORCH_CHECK(model && model->get_solver().get_step_names() == source->get_solver().get_step_names());
        return model;
    }

    /// Checks a NumPy fixture with distinct values at every point and a surface spanning two blocks.
    /// @param[in] p_input Python object array in the legacy format.
    /// @param[in] p_output Converted model in the build directory.
    void check_fields(const std::filesystem::path &p_input, const std::filesystem::path &p_output)
    {
        using namespace torchfea;
        const auto model = convert_and_reload(p_input, p_output);
        const auto &assembly = model->get_definition();
        const auto &part = *assembly.get_parts().at("part");
        const auto &wedge = *part.get_elements().at("wedge");
        const auto &law = dynamic_cast<const NeoHookeanDefinition &>(*wedge.get_materials().at("mat"));
        const auto expected = torch::tensor({{1.f, 4.f}, {2.f, 5.f}, {3.f, 6.f}});
        TORCH_CHECK(law.m_parameters.m_mu.equal(expected));
        TORCH_CHECK(law.m_parameters.m_kappa.equal(10 * expected));
        TORCH_CHECK(wedge.get_material_element_indices().at("mat") == std::vector<int64_t>({0, 1, 2}));
        const auto &tet = *part.get_elements().at("tet");
        const auto &elastic = dynamic_cast<const LinearElasticDefinition &>(*tet.get_materials().at("mat"));
        TORCH_CHECK(elastic.m_parameters.m_E.equal(torch::tensor({10.f, 20.f}).reshape({2, 1})));
        const std::vector<SurfaceGroup> groups{{"wedge", {0, 2}, 1}, {"tet", {0}, 1}};
        TORCH_CHECK(part.get_surfaces().at("top")->m_groups == groups);
        const auto &point = assembly.get_reference_points().at("point")->m_parameters.m_node;
        TORCH_CHECK(point.is_floating_point() && point.equal(torch::tensor({1., 2., 3.})));
        model->initialize();
    }

    /// @param[in] p_input Original pre-refactor fixture.
    /// @param[in] p_output New archive in the build directory.
    /// @param[in] p_coupled Whether this fixture contains a coupled reference point.
    void check_model(const std::filesystem::path &p_input, const std::filesystem::path &p_output, const bool p_coupled)
    {
        using namespace torchfea;
        const auto restored = convert_and_reload(p_input, p_output);
        const auto &definition = restored->get_definition();
        const auto &part = *definition.get_parts().at("solid");
        const auto &tet = *part.get_elements().at("tet");
        TORCH_CHECK(part.m_parameters.m_nodes.size(0) == 4);
        TORCH_CHECK(tet.m_elems == std::vector<std::vector<int64_t>>({{0, 1, 2, 3}}));
        TORCH_CHECK(part.get_node_sets().at("base") == std::vector<int64_t>({0, 1, 2}));
        const auto &surface = *part.get_surfaces().at(p_coupled ? "top" : "face");
        TORCH_CHECK(surface.m_groups == std::vector<SurfaceGroup>({{"tet", {0}, 2}}));
        const auto &material = *tet.get_materials().at("material");
        if (p_coupled)
        {
            TORCH_CHECK(definition.get_constraints().contains("couple"));
            TORCH_CHECK(definition.get_reference_points().contains("rp"));
            TORCH_CHECK(dynamic_cast<const LinearElasticDefinition &>(material).m_parameters.m_E.item<float>() == 15.f);
        }
        else
        {
            TORCH_CHECK(part.get_surfaces().at("extern")->m_groups.size() == 4);
            TORCH_CHECK(dynamic_cast<const MooneyRivlinDefinition &>(material).m_parameters.m_c10.item<float>() == .6f);
        }
        const auto &solver = restored->get_solver();
        TORCH_CHECK(solver.get_options().m_tolerance == 1e-10);
        TORCH_CHECK(solver.get_step_names() == std::vector<std::string>{"legacy"});
        const auto &load = *solver.get_step("legacy").m_load_parameters.at("pressure");
        TORCH_CHECK(dynamic_cast<const PressureParameters &>(load).get_pressure().item<float>() == .02f);
        const auto results = restored->solve();
        TORCH_CHECK(results.size() == 1 && results.front().m_converged);
        TORCH_CHECK(results.front().m_gc.isfinite().all().item<bool>());
        check_rejected(p_output);
    }
}

/// @param[in] argc Argument count including the executable.
/// @param[in] argv Fixture and output directories.
/// @return Zero after the conversion and solve checks pass.
int main(int argc, char **argv)
{
    TORCH_CHECK(argc == 3, "Provide fixture and test output directories.");
    const std::filesystem::path input(argv[1]);
    const std::filesystem::path output(argv[2]);
    std::filesystem::create_directories(output);
    check_model(input / "capi-model.npz", output / "pressure.tfea", false);
    check_model(input / "hash-model.npz", output / "couple.tfea", true);
    check_fields(input / "fields.npz", output / "fields.tfea");
    return 0;
}
