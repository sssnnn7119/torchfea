#include "assembly_fixture.h"
#include "assembly/assembly.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/penalty_dof.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/linear_elastic.h"
#include "serialization/archive.h"

#include <c10/util/Exception.h>
#include <torch/csrc/autograd/autograd.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace torchfea;

    // The driver maps q to x = 2q. With no extra coordinate it maps x to y = 2x.
    struct DriverDefinition final : ConstraintDefinition
    {
        uint64_t m_count = 1;

        /// @return Isolated test definition for this constraint.
        std::shared_ptr<const ConstraintDefinition> clone() const override
        {
            return std::make_shared<DriverDefinition>(*this);
        }

        /// @return Driver for this test or an empty component for the failure case.
        std::shared_ptr<BaseConstraint> _create_component() const override;

        /// @return Type name for this test definition.
        std::string_view get_type() const noexcept override { return "Driver"; }

        /// Writes the number of extra driver coordinates.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override { p_out.integer(this->m_count); }
    };

    class Driver final : public BaseConstraint
    {
    public:
        /// @param[in] p_assembly Prepared device cache.
        void modify_R_K(const torch::Tensor &, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override
        {
            p_force = p_force.index_add(0, this->m_input_indices, 2 * p_force.index_select(0, this->m_output_indices))
                          .index_fill(0, this->m_output_indices, 0.);
            if (p_indices.defined())
            {
                TORCH_CHECK(p_indices.numel() == 2 && p_indices.eq(this->m_output_indices).all().item<bool>());
                p_indices = this->m_indices;
                p_values = 4 * p_values;
            }
        }

        /// @param[in,out] p_assembly Device cache to update.
        void prepare() override
        {
            BaseConstraint::prepare();

            const auto assembly = this->get_parent().lock();
            TORCH_CHECK(assembly->get_reference_point("point").m_node.defined());
            TORCH_CHECK(assembly->get_num_rgc_dofs() == 7 && assembly->get_num_gc_dofs() == 1);
            this->m_indices = torch::stack({this->m_input_indices, this->m_input_indices});
        }

        explicit Driver(const DriverDefinition &p_definition) : m_definition(p_definition) {}

        const DriverDefinition &get_definition() const override { return this->m_definition; }

        /// @return Number of extra independent coordinates.
        uint64_t _get_required_rgc_dofs() const override { return this->m_definition.m_count; }

        /// @param[in,out] p_rgc Displacements to reconstruct.
        /// @param[in] p_assembly Device indices when evaluating the prepared model.
        void modify_RGC(torch::Tensor &p_rgc) const override
        {
            const auto input = torch::tensor(this->m_input_dofs, torch::kLong);
            const auto output = torch::tensor(this->m_output_dofs, torch::kLong);
            p_rgc.index_copy_(0, output, 2 * p_rgc.index_select(0, input));
        }

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable driver snapshot.
        /// Transfers the chain's numbering and prepared test indices.
        std::shared_ptr<BaseConstraint> shallow_copy(torch::Device p_device) const override
        {
            auto copy = std::make_shared<Driver>(this->m_definition);
            copy->m_device = p_device;
            copy->m_rgc_slice = this->m_rgc_slice;
            copy->m_input_dofs = this->m_input_dofs;
            copy->m_output_dofs = this->m_output_dofs;
            if (this->m_indices.defined())
            {
                copy->m_indices = this->m_indices.to(p_device);
                copy->m_input_indices = this->m_input_indices.to(p_device);
                copy->m_output_indices = this->m_output_indices.to(p_device);
            }
            return copy;
        }

    private:
        /// Verifies that each driver is bound once, including independent assembly copies.
        /// @param[in] p_parent Assembly owning this driver.
        void bind_parent(std::weak_ptr<const Assembly> p_parent) override
        {
            TORCH_CHECK(this->get_parent().expired());
            AssemblyMember::bind_parent(std::move(p_parent));
        }

        /// Resolves the driver and output on the CPU model.
        void build_dofs() override
        {
            const auto assembly = this->get_parent().lock();
            const auto &point = assembly->get_reference_point("point");
            const auto [start, end] = this->get_rgc_slice();
            const auto x = point.get_rgc_slice().first;
            this->m_input_dofs = {start == end ? x : start};
            this->m_output_dofs = {start == end ? x + 1 : x};
        }

        DriverDefinition m_definition;
        torch::Tensor m_indices; ///< COO indices for the driver.
    };

    std::shared_ptr<BaseConstraint> DriverDefinition::_create_component() const
    {
        return std::make_shared<Driver>(*this);
    }

    struct MissingConstraintDefinition final : ConstraintDefinition
    {
        /// @return Isolated test definition for this constraint.
        std::shared_ptr<const ConstraintDefinition> clone() const override
        {
            return std::make_shared<MissingConstraintDefinition>(*this);
        }

        /// @return Driver for this test or an empty component for the failure case.
        std::shared_ptr<BaseConstraint> _create_component() const override { return nullptr; }

        /// @return Type name for this test definition.
        std::string_view get_type() const noexcept override { return "MissingConstraint"; }

        /// The registered tag fully describes this fieldless test definition.
        void write_fields(archive::Writer &) const override {}
    };

    void check_extra_dofs()
    {
        AssemblyDefinition invalid;
        invalid.set_constraint(std::make_shared<MissingConstraintDefinition>(), "broken");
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
        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(torch::zeros({3}, torch::kDouble))),
            "point");
        definition.set_constraint(std::make_shared<DriverDefinition>(), "point");
        definition.set_load(std::make_shared<PenaltyDofDefinition>("point", 0, "rp"), "target");
        FEAController controller(definition);
        auto &assembly = controller.initialize();
        const auto &driver = assembly.get_constraint("point");
        TORCH_CHECK(driver.get_parent().lock().get() == &assembly);
        TORCH_CHECK(assembly.get_num_rgc_dofs() == 7 && assembly.get_num_gc_dofs() == 1);
        TORCH_CHECK(assembly.get_rgc_slice() == std::make_pair(int64_t{0}, int64_t{7}));
        TORCH_CHECK(assembly.get_reference_point("point").get_num_rgc_dofs() == 6);
        TORCH_CHECK(driver.get_num_rgc_dofs() == 1 && driver.get_rgc_slice().first == 6);
        TORCH_CHECK(assembly.get_load("target").get_num_rgc_dofs() == 0);
        const auto owner = driver.get_parent();
        {
            assembly.prepare();
            const auto device = assembly.shallow_copy(torch::kMeta);
            TORCH_CHECK(device->get_constraint("point").m_input_indices.is_meta());
            TORCH_CHECK(device->get_constraint("point").get_rgc_slice() == driver.get_rgc_slice());
            // Preparation belongs to the CPU model. A rejected call leaves the device workspace intact.
            bool rejected = false;
            try
            {
                device->prepare();
            }
            catch (const c10::Error &)
            {
                rejected = true;
            }
            TORCH_CHECK(rejected && device->is_prepared() && device->get_rgc().is_meta());
        }
        assembly.prepare();
        TORCH_CHECK(driver.get_rgc_slice() == std::make_pair(int64_t{6}, int64_t{7}));
        const WorkCondition step{
            "trial",
            {{"target", std::make_shared<PenaltyDofParameters>(torch::tensor(3., torch::kDouble),
                                                               torch::tensor(.4, torch::kDouble))}}};
        assembly.apply(nullptr, step, 1.);
        const auto local_model = assembly.shallow_copy(torch::kCPU);
        TORCH_CHECK(&local_model->get_constraint("point") == &driver);
        TORCH_CHECK(local_model->get_num_rgc_dofs() == 7 && local_model->get_num_gc_dofs() == 1);
        const auto gc = torch::tensor({.1}, torch::kDouble).requires_grad_(true);
        const auto expected = torch::tensor({.2, 0., 0., 0., 0., 0., .1}, torch::kDouble);
        TORCH_CHECK(local_model->gc_to_rgc(gc).equal(expected));
        const auto system = local_model->assemble_gc_system(gc);
        local_model->total_potential_energy(gc).backward();
        TORCH_CHECK(torch::allclose(system.m_force, gc.grad()));
        TORCH_CHECK(system.m_indices.eq(0).all().item<bool>() && system.m_values.item<double>() == 12.);
        assembly.prepare();
        TORCH_CHECK(assembly.get_rgc().equal(torch::zeros_like(expected)));
        TORCH_CHECK(local_model->get_rgc().equal(expected));

        controller.get_solver().add_step(step);
        const auto result = controller.solve().front();
        TORCH_CHECK(result.m_converged && std::abs(result.m_gc.item<double>() - .2) < 1e-8);

        TORCH_CHECK(owner.lock().get() == &controller.get_assembly());
        // Explicit initialization replaces the model. Retained snapshots remain independent.
        controller.initialize();
        TORCH_CHECK(owner.expired());
        TORCH_CHECK(local_model->get_constraint("point").get_rgc_slice() == std::make_pair(int64_t{6}, int64_t{7}));
        TORCH_CHECK(local_model->get_rgc_slice("point") == std::make_pair(int64_t{0}, int64_t{6}));
        TORCH_CHECK(local_model->gc_to_rgc(gc).equal(expected));
        const auto retained = local_model->assemble_gc_system(gc);
        TORCH_CHECK(retained.m_force.equal(system.m_force) && retained.m_values.equal(system.m_values));

        // "follower" sorts before "point" but depends on it. Expand q -> x -> y and pull back in reverse.
        auto chain = definition;
        auto follower = std::make_shared<DriverDefinition>();
        follower->m_count = 0;
        chain.set_constraint(follower, "follower");
        chain.set_load(std::make_shared<PenaltyDofDefinition>("point", 1, "rp"), "target");
        FEAController chained(std::move(chain));
        auto &model = chained.initialize();
        const auto input = torch::tensor({.05}, torch::kDouble);
        const auto full = torch::tensor({.1, .2, 0., 0., 0., 0., .05}, torch::kDouble);
        TORCH_CHECK(model.gc_to_rgc(input).equal(full));
        model.prepare();
        auto &prepared = model;
        prepared.apply(nullptr, step, 1.);
        TORCH_CHECK(prepared.gc_to_rgc(input).equal(full));
        const auto reduced = prepared.assemble_gc_system(input);
        TORCH_CHECK(reduced.m_values.item<double>() == 48.);
        TORCH_CHECK(torch::allclose(reduced.m_force, torch::tensor({-2.4}, torch::kDouble)));
        TORCH_CHECK(prepared.assemble_gc_force(input).equal(reduced.m_force));

        auto oversized = std::make_shared<DriverDefinition>();
        oversized->m_count = std::numeric_limits<uint64_t>::max();
        definition.set_constraint(oversized, "point");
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

    void check_rgc(Assembly &p_assembly, const torch::Tensor &p_q, const torch::Tensor &p_d)
    {
        TORCH_CHECK(p_assembly.get_num_rgc_dofs() == 18 && p_assembly.get_num_gc_dofs() == 12);
        TORCH_CHECK(p_assembly.get_instance("ins").get_rgc_slice() == std::make_pair(int64_t{0}, int64_t{12}));
        TORCH_CHECK(p_assembly.get_reference_point("rp").get_rgc_slice() == std::make_pair(int64_t{12}, int64_t{18}));
        const auto empty = std::make_pair(int64_t{18}, int64_t{18});
        TORCH_CHECK(p_assembly.get_load("p").get_rgc_slice() == empty);
        TORCH_CHECK(p_assembly.get_constraint("rigid").get_rgc_slice() == empty);
        auto local = p_assembly.shallow_copy(torch::kCPU);
        auto &worker = *local;
        TORCH_CHECK(&worker.get_constraint("rigid") == &p_assembly.get_constraint("rigid"));
        TORCH_CHECK(&worker.get_load("p") != &p_assembly.get_load("p"));
        TORCH_CHECK(worker.get_load("p").get_rgc_slice() == empty);
        const auto q = p_q.clone().requires_grad_(true);
        const auto q2 = (p_q + .01 * p_d).requires_grad_(true);
        const auto first = p_assembly.gc_to_rgc(q);
        const auto first_energy = first.square().sum();
        const auto second = p_assembly.gc_to_rgc(q2);
        const auto second_energy = second.square().sum();
        TORCH_CHECK(p_assembly.get_rgc().equal(second.detach()) && !p_assembly.get_rgc().requires_grad());
        {
            const at::NoGradGuard numeric;
            const auto saved = p_assembly.gc_to_rgc(q);
            p_assembly.assemble_gc_system(q2);
            TORCH_CHECK(saved.equal(first) && p_assembly.get_rgc().equal(second));
            worker.total_potential_energy(q);
            TORCH_CHECK(worker.get_rgc().equal(first) && p_assembly.get_rgc().equal(second));
        }
        first_energy.backward();
        second_energy.backward();
        constexpr double h = 1e-6;
        const auto energy = [&](const torch::Tensor &p_gc) { return p_assembly.gc_to_rgc(p_gc).square().sum(); };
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
    auto mat = std::make_shared<LinearElasticDefinition>(LinearElasticParameters(torch::tensor(8.), torch::tensor(.2)));
    PartDefinition mesh{PartParameters(X)};
    mesh.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, mat), "tet");
    mesh.set_node_set({1, 3}, "tip");
    mesh.add_surface(torchfea::SurfaceDefinition({{"tet", {0}, 2}}), "face");
    AssemblyDefinition def;
    def.add_part(torchfea::PartDefinition(std::move(mesh)), "part");
    def.add_instance(torchfea::InstanceDefinition("part", InstanceParameters()), "ins");
    def.add_reference_point(ReferencePointDefinition(ReferencePointParameters(X[0])), "rp");
    def.add_constraint(CoupleDefinition("ins", "tip", "rp"), "rigid");
    def.add_load(PressureDefinition("ins", "face"), "p");
    FEAController controller(std::move(def));
    auto &assembly = controller.initialize();
    const auto &couple = dynamic_cast<const Couple &>(assembly.get_constraint("rigid"));
    TORCH_CHECK(couple.get_input_dofs() == std::vector<int64_t>({12, 13, 14, 15, 16, 17}));
    TORCH_CHECK(couple.get_output_dofs() == std::vector<int64_t>({3, 4, 5, 9, 10, 11}));
    TORCH_CHECK(assembly.get_free_rgc_indices() == std::vector<int64_t>({0, 1, 2, 6, 7, 8, 12, 13, 14, 15, 16, 17}));
    const auto offsets = couple.get_offsets();
    TORCH_CHECK(offsets.equal(torch::stack({X[1], X[3]})));
    TORCH_CHECK(assembly.gc_to_rgc(assembly.get_initial_gc()).equal(torch::zeros({18}, torch::kDouble)));
    const auto local_model = assembly.shallow_copy(torch::kCPU);
    local_model->prepare();
    {
        const auto device = local_model->shallow_copy(torch::kMeta);
        const auto &copy = *device;
        TORCH_CHECK(copy.get_constraint("rigid").m_input_indices.is_meta());
        TORCH_CHECK(copy.get_constraint("rigid").m_output_indices.is_meta());
        TORCH_CHECK(copy.get_num_gc_dofs() == 12 && copy.get_num_rgc_dofs() == 18);
    }
    local_model->apply(nullptr, {"p", {{"p", std::make_shared<PressureParameters>(torch::tensor(.2))}}}, 1.);
    const auto q = torch::arange(1, 13, torch::kDouble) * .01;
    const auto d = torch::arange(12, torch::kDouble).cos();
    constexpr double h = 1e-6;
    const auto sys = local_model->assemble_gc_system(q);
    const auto K = torch::sparse_coo_tensor(sys.m_indices, sys.m_values, {12, 12}).to_dense();
    TORCH_CHECK(torch::allclose(
        K.mv(d), (local_model->assemble_gc_force(q + h * d) - local_model->assemble_gc_force(q - h * d)) / (2 * h),
        1e-6, 1e-8));
    TORCH_CHECK(torch::allclose(
        sys.m_force.dot(d),
        (local_model->total_potential_energy(q + h * d) - local_model->total_potential_energy(q - h * d)) / (2 * h),
        1e-6, 1e-8));
    const auto full = local_model->assemble_rgc_force(q);
    TORCH_CHECK(full.numel() == 18 && local_model->get_initial_gc().numel() == 12);

    TORCH_CHECK(torch::equal(assembly.gc_to_rgc(q), local_model->gc_to_rgc(q)));
    check_rgc(*local_model, q, d);
    check_extra_dofs();

    AssemblyDefinition invalid_definition;
    invalid_definition.add_instance(InstanceDefinition("unregistered"), "ins");
    bool rejected = false;
    try
    {
        invalid_definition.create_component();
    }
    catch (const std::out_of_range &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected);
    TORCH_CHECK(torch::allclose(local_model->assemble_rgc_force(q), full));

    // A rebuilt assembly sees the edited input while the previous worker retains its geometry.
    const auto design = (2. * X).requires_grad_(true);
    controller.get_definition().set_part_parameters("part", PartParameters(design));
    TORCH_CHECK(couple.get_offsets().equal(offsets));
    auto &rebuilt = controller.initialize();
    const auto &updated = dynamic_cast<const Couple &>(rebuilt.get_constraint("rigid"));
    TORCH_CHECK(updated.get_offsets().equal(2. * offsets));
    TORCH_CHECK(dynamic_cast<const Couple &>(local_model->get_constraint("rigid")).get_offsets().equal(offsets));
    const auto expanded = rebuilt.gc_to_rgc(q);
    rebuilt.prepare();
    TORCH_CHECK(updated.get_offsets().equal(2. * offsets));
    const auto cached = rebuilt.gc_to_rgc(q);
    TORCH_CHECK(cached.equal(expanded));
    const auto direct_gradient = torch::autograd::grad({expanded.sum()}, {design}, {}, true).front();
    const auto cached_gradient = torch::autograd::grad({cached.sum()}, {design}).front();
    TORCH_CHECK(direct_gradient.norm().item<double>() > 0. && torch::allclose(direct_gradient, cached_gradient));
}
