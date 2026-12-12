#include "assembly/assembly.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/penalty_dof.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/linear_elastic.h"

#include <c10/util/Exception.h>

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace torchfea;

    // A constraint with its own independent coordinate q and one output u_x = 2q.
    struct DriverDefinition final : ConstraintDefinition
    {
        uint64_t m_count = 1;

        std::shared_ptr<BaseConstraint> create_component() const override;
    };

    class DriverRuntime final : public BaseConstraintRuntime
    {
    public:
        DriverRuntime(torch::Device p_device, const DriverDefinition &p_def) : m_count(p_def.m_count)
        {
            this->m_device = resolve_device(p_device);
        }

        uint64_t get_num_rgc_dofs() const override { return this->m_count; }

        void modify_RGC(torch::Tensor &p_rgc) const override
        {
            p_rgc.index_copy_(0, this->m_output_dofs, 2 * p_rgc.index_select(0, this->m_input_dofs));
        }

        void modify_R_K(const torch::Tensor &, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override
        {
            p_force = p_force.index_add(0, this->m_input_dofs, 2 * p_force.index_select(0, this->m_output_dofs))
                          .index_fill(0, this->m_output_dofs, 0.);
            if (p_indices.defined())
            {
                TORCH_CHECK(p_indices.numel() == 2 && p_indices.eq(0).all().item<bool>());
                p_indices = this->m_indices;
                p_values = 4 * p_values;
            }
        }

    private:
        uint64_t m_count;
        torch::Tensor m_indices;

        void build_dofs() override
        {
            const auto assembly = this->get_assembly_runtime();
            const auto &point = assembly->get_reference_point("point");
            TORCH_CHECK(!point.m_node.defined());
            const auto [start, end] = this->get_rgc_slice();
            TORCH_CHECK(start == 6 && end == 7);
            this->m_input_dofs = torch::arange(start, end, torch::kLong);
            this->m_output_dofs = torch::tensor({point.get_rgc_slice().first}, torch::kLong);
        }

        void initialize() override
        {
            const auto assembly = this->get_assembly_runtime();
            TORCH_CHECK(assembly->get_reference_point("point").m_node.defined());
            TORCH_CHECK(assembly->get_num_rgc_dofs() == 7 && assembly->get_num_gc_dofs() == 1);
            this->m_indices = torch::stack({this->m_input_dofs, this->m_input_dofs});
        }
    };

    class Driver final : public BaseConstraint
    {
    public:
        explicit Driver(const DriverDefinition &p_definition) : m_definition(p_definition) {}

        const DriverDefinition &get_definition() const override { return this->m_definition; }

        void set_parameters(const ComponentParameters &) override {}
        BaseConstraintRuntime &get_runtime(torch::Device) override { return *this->m_runtime; }
        const BaseConstraintRuntime &get_runtime(torch::Device) const override { return *this->m_runtime; }
        void clear_runtimes() override { this->m_runtime.reset(); }

    private:
        DriverDefinition m_definition;
        std::shared_ptr<DriverRuntime> m_runtime;

        std::shared_ptr<BaseConstraintRuntime> create_runtime(torch::Device p_device) override
        {
            TORCH_CHECK(!this->get_parent().expired());
            this->m_runtime = std::make_shared<DriverRuntime>(p_device, this->m_definition);
            TORCH_CHECK(this->m_runtime->get_rgc_slice() == std::make_pair(int64_t{0}, int64_t{0}));
            return this->m_runtime;
        }
    };

    std::shared_ptr<BaseConstraint> DriverDefinition::create_component() const
    {
        return std::make_shared<Driver>(*this);
    }

    struct MissingConstraintDefinition final : ConstraintDefinition
    {
        std::shared_ptr<BaseConstraint> create_component() const override { return nullptr; }
    };

    void check_extra_dofs()
    {
        AssemblyDefinition invalid;
        invalid.m_constraints_def["broken"] = std::make_shared<MissingConstraintDefinition>();
        bool rejected = false;
        try
        {
            invalid.create_component();
        }
        catch (const c10::Error &error)
        {
            rejected = std::string(error.what()).find("Missing constraint model: broken") != std::string::npos;
        }
        TORCH_CHECK(rejected);

        AssemblyDefinition definition;
        definition.m_reference_points_def["point"] = std::make_shared<ReferencePointDefinition>(
            ReferencePointParameters(torch::zeros({3}, torch::kDouble)));
        definition.m_constraints_def["point"] = std::make_shared<DriverDefinition>();
        definition.m_loads_def["target"] = std::make_shared<PenaltyDofDefinition>("point", 0, "rp");
        FEAController controller(definition);
        auto &assembly = controller.build_assembly();
        const auto &driver = assembly.get_constraint("point");
        TORCH_CHECK(driver.get_parent().lock().get() == &assembly);
        const auto owner = driver.get_parent();
        assembly.build_runtimes();
        TORCH_CHECK(driver.get_runtime().get_rgc_slice() == std::make_pair(int64_t{6}, int64_t{7}));
        const WorkCondition step{"trial", {{"target", std::make_shared<PenaltyDofParameters>(
            torch::tensor(3., torch::kDouble), torch::tensor(.4, torch::kDouble))}}};
        assembly.get_runtime().apply(nullptr, step, 1.);
        const auto runtime = assembly.get_shared_runtime();
        TORCH_CHECK(runtime->get_constraint("point").get_rgc_slice() == driver.get_runtime().get_rgc_slice());
        TORCH_CHECK(runtime->get_num_rgc_dofs() == 7 && runtime->get_num_gc_dofs() == 1);
        const auto gc = torch::tensor({.1}, torch::kDouble).requires_grad_(true);
        const auto expected = torch::tensor({.2, 0., 0., 0., 0., 0., .1}, torch::kDouble);
        TORCH_CHECK(runtime->gc_to_rgc(gc).equal(expected));
        const auto system = runtime->assemble_gc_system(gc);
        runtime->total_potential_energy(gc).backward();
        TORCH_CHECK(torch::allclose(system.m_force, gc.grad()));
        TORCH_CHECK(system.m_indices.eq(0).all().item<bool>() && system.m_values.item<double>() == 12.);
        assembly.build_runtimes();
        TORCH_CHECK(assembly.get_runtime().get_rgc().equal(torch::zeros_like(expected)));
        TORCH_CHECK(runtime->get_rgc().equal(expected));

        controller.get_solver().add_step(step);
        const auto result = controller.solve().front();
        TORCH_CHECK(result.m_converged && std::abs(result.m_gc.item<double>() - .2) < 1e-8);

        // The controller replaced the original model. Its retained runtime still owns the complete system.
        TORCH_CHECK(owner.expired());
        TORCH_CHECK(runtime->gc_to_rgc(gc).equal(expected));
        const auto retained = runtime->assemble_gc_system(gc);
        TORCH_CHECK(retained.m_force.equal(system.m_force) && retained.m_values.equal(system.m_values));

        auto oversized = std::make_shared<DriverDefinition>();
        oversized->m_count = std::numeric_limits<uint64_t>::max();
        definition.m_constraints_def["point"] = oversized;
        try
        {
            FEAController invalid(definition);
            invalid.initialize();
        }
        catch (const c10::Error &error)
        {
            TORCH_CHECK(std::string(error.what()).find("LibTorch index limit") != std::string::npos);
            return;
        }
        TORCH_CHECK(false, "Expected rejection before allocating an overflowing RGC range.");
    }

    void check_rgc(AssemblyRuntime &p_runtime, const torch::Tensor &p_q, const torch::Tensor &p_d)
    {
        TORCH_CHECK(p_runtime.get_num_rgc_dofs() == 18 && p_runtime.get_num_gc_dofs() == 12);
        TORCH_CHECK(p_runtime.get_instance("ins").get_rgc_slice() == std::make_pair(int64_t{0}, int64_t{12}));
        TORCH_CHECK(p_runtime.get_reference_point("rp").get_rgc_slice() ==
                    std::make_pair(int64_t{12}, int64_t{18}));
        const auto empty = std::make_pair(int64_t{18}, int64_t{18});
        TORCH_CHECK(p_runtime.get_load("p").get_rgc_slice() == empty);
        TORCH_CHECK(p_runtime.get_constraint("rigid").get_rgc_slice() == empty);
        AssemblyRuntime worker(p_runtime);
        TORCH_CHECK(worker.get_load("p").get_rgc_slice() == empty);
        const auto q = p_q.clone().requires_grad_(true);
        const auto q2 = (p_q + .01 * p_d).requires_grad_(true);
        const auto first = p_runtime.gc_to_rgc(q);
        const auto first_energy = first.square().sum();
        const auto second = p_runtime.gc_to_rgc(q2);
        const auto second_energy = second.square().sum();
        TORCH_CHECK(p_runtime.get_rgc().equal(second.detach()) && !p_runtime.get_rgc().requires_grad());
        {
            const at::NoGradGuard numeric;
            const auto saved = p_runtime.gc_to_rgc(q);
            p_runtime.assemble_gc_system(q2);
            TORCH_CHECK(saved.equal(first) && p_runtime.get_rgc().equal(second));
            worker.total_potential_energy(q);
            TORCH_CHECK(worker.get_rgc().equal(first) && p_runtime.get_rgc().equal(second));
        }
        first_energy.backward();
        second_energy.backward();
        constexpr double h = 1e-6;
        const auto energy = [&](const torch::Tensor &p_gc) { return p_runtime.gc_to_rgc(p_gc).square().sum(); };
        for (const auto &gc : {q, q2})
        {
            const auto diff = (energy(gc + h * p_d) - energy(gc - h * p_d)) / (2 * h);
            TORCH_CHECK(torch::allclose(gc.grad().dot(p_d), diff, 1e-6, 1e-8));
        }
    }
}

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
    auto *const runtime = &controller.initialize().get_runtime();
    runtime->apply(nullptr, {"p", {{"p", std::make_shared<PressureParameters>(torch::tensor(.2))}}}, 1.);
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

    check_rgc(*runtime, q, d);
    check_extra_dofs();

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
