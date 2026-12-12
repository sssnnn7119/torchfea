#include "assembly/assembly.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/linear_elastic.h"

#include <c10/util/Exception.h>

#include <cstdint>
#include <utility>
#include <vector>

/// Verifies rigid-coupling force and tangent against energy and force differences.
///
/// @return Zero after all numerical checks succeed.
int main()
{
    using namespace torchfea;
    const auto X = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
    auto mat = std::make_shared<LinearElasticDefinition>(
        LinearElasticParameters(torch::tensor(8.), torch::tensor(.2)));
    PartDefinition mesh{PartParameters(X)};
    mesh.m_elements_def.emplace(
        "tet", std::make_shared<C3D4Definition>(
                   std::vector<int64_t>{0}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, mat));
    mesh.m_node_sets.emplace("tip", std::vector<int64_t>{1, 3});
    mesh.m_surfaces.emplace("face", std::vector<std::pair<std::vector<int64_t>, int64_t>>{{{0}, 2}});
    AssemblyDefinition def;
    def.m_parts_def.emplace("part", std::make_shared<torchfea::PartDefinition>(std::move(mesh)));
    def.m_instances_def.emplace(
        "ins", std::make_shared<torchfea::InstanceDefinition>("part", InstanceParameters()));
    def.m_reference_points_def.emplace(
        "rp", std::make_shared<ReferencePointDefinition>(ReferencePointParameters(X[0])));
    def.m_constraints_def.emplace("rigid", std::make_shared<CoupleDefinition>("ins", "tip", "rp"));
    def.m_loads_def.emplace("p", std::make_shared<PressureDefinition>("ins", "face"));
    FEAController controller(std::move(def));
    auto *const runtime = &controller.build_assembly().get_runtime();
    runtime->apply(nullptr, {"p", {{"p", std::make_shared<PressureParameters>(torch::tensor(.2))}}, {}}, 1.);
    const auto q = torch::arange(1, 13, torch::kDouble) * .01;
    const auto d = torch::arange(12, torch::kDouble).cos();
    constexpr double h = 1e-6;
    const auto sys = runtime->assemble_gc_system(q);
    const auto K = torch::sparse_coo_tensor(sys.m_indices, sys.m_values, {12, 12}).to_dense();
    TORCH_CHECK(torch::allclose(
        K.mv(d), (runtime->assemble_gc_force(q + h * d) - runtime->assemble_gc_force(q - h * d)) / (2 * h),
        1e-6, 1e-8));
    TORCH_CHECK(torch::allclose(
        sys.m_force.dot(d),
        (runtime->total_potential_energy(q + h * d) - runtime->total_potential_energy(q - h * d)) / (2 * h),
        1e-6, 1e-8));
    const auto full = runtime->assemble_rgc_force(q);
    TORCH_CHECK(full.numel() == 18 && runtime->get_initial_gc().numel() == 12);

    AssemblyDefinition invalid_definition;
    invalid_definition.m_instances_def.emplace("ins", std::make_shared<InstanceDefinition>("unregistered"));
    const auto revision = runtime->get_revision();
    bool rejected = false;
    try
    {
        invalid_definition.create_component();
    }
    catch (const std::out_of_range &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected && runtime->get_revision() == revision);
    TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(q), full));
}
