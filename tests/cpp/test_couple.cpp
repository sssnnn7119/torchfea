#include "controller.h"
#include "model/assembler.h"
#include "model/constraints/couple.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/loads/pressure.h"

#include <c10/util/Exception.h>

#include <utility>

/// Verifies rigid-coupling force and tangent against energy and force differences.
///
/// @return Zero after all numerical checks succeed.
int main()
{
    using namespace torchfea;
    const auto X = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
    auto mat = std::make_shared<LinearElastic>(LinearElasticDefinition{},
                                               LinearElasticParameters(torch::tensor(8.), torch::tensor(.2)));
    PartDefinition mesh;
    mesh.m_elements.emplace("tet", std::make_shared<C3D4>(ElementDefinition(
                                       torch::arange(4, torch::kLong).reshape({1, 4}), mat)));
    mesh.m_node_sets.emplace("tip", torch::tensor({1, 3}, torch::kLong));
    mesh.m_surfaces.emplace("face", torch::tensor({{1, 2, 3}}, torch::kLong));
    auto part = std::make_shared<Part>(mesh, PartParameters(X));
    AssemblyDefinition def;
    def.m_instances.emplace("ins", std::pair{std::make_unique<InstanceDefinition>("part"),
                                             std::make_unique<InstanceParameters>()});
    def.m_reference_points.emplace("rp", std::pair{std::make_unique<ReferencePointDefinition>(),
                                                   std::make_unique<ReferencePointParameters>(X[0])});
    def.m_constraints.emplace("rigid", std::pair{std::make_unique<CoupleDefinition>("ins", "tip", "rp"),
                                                 std::make_unique<EmptyParameters>()});
    def.m_loads.emplace("p", std::make_unique<PressureDefinition>("ins", "face"));
    FEAController controller(std::move(def), {{"part", part}});
    auto *const runtime = &controller.get_assembler();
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
    invalid_definition.m_instances.emplace("ins", std::pair{std::make_unique<InstanceDefinition>("part"),
                                                            std::make_unique<InstanceParameters>()});
    invalid_definition.m_reference_points.emplace(
        "rp", std::pair{std::make_unique<ReferencePointDefinition>(),
                        std::make_unique<ReferencePointParameters>(X[0])});
    invalid_definition.m_constraints.emplace(
        "rigid", std::pair{std::make_unique<CoupleDefinition>("ins", "tip", "rp"),
                           std::make_unique<PressureParameters>(torch::tensor(.2))});
    controller.get_assembly().set_definition(std::move(invalid_definition));
    const auto revision = runtime->get_revision();
    bool rejected = false;
    try
    {
        runtime->update();
    }
    catch (const c10::Error &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected && runtime->get_revision() == revision);
    TORCH_CHECK(torch::allclose(runtime->assemble_rgc_force(q), full));
}
