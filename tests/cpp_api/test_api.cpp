#include <torchfea.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

template <class T>
concept CanBorrowSolver = requires(T &&p_controller) { std::move(p_controller).get_solver(); };
template <class T>
concept CanBorrowAssembly = requires(T &&p_controller) { std::move(p_controller).get_assembly(); };
template <class T>
concept CanBorrowDefinition = requires(T &&p_controller) { std::move(p_controller).get_definition(); };

/// Check definition ownership, borrowed controller views and C error translation.
/// @return Zero when the retained model survives its original input handles.
int main()
{
    using namespace torchfea::api;
    static_assert(!std::is_copy_constructible_v<FEAController>);
    static_assert(!std::is_copy_constructible_v<AssemblyDefinition>);
    static_assert(std::is_nothrow_move_constructible_v<PartDefinition>);
    static_assert(std::is_copy_constructible_v<AssemblyDefinitionView>);

    static_assert(!CanBorrowSolver<FEAController>);
    static_assert(!CanBorrowAssembly<FEAController>);
    static_assert(!CanBorrowDefinition<FEAController>);

    AssemblyDefinition initial;
    const auto *original = initial.get();
    AssemblyDefinition moved(std::move(initial));
    AssemblyDefinition model;
    model = std::move(moved);
    if (initial.get() || moved.get() || model.get() != original)
    {
        throw std::runtime_error("Moving a definition left a dangling view");
    }
    const std::int64_t connectivity[] = {0, 1, 2, 3};
    const std::int64_t rows[] = {0};
    {
        const auto material = MaterialDefinition::linear_elastic(Tensor::scalar(1.), Tensor::scalar(0.3));
        auto block = ElementDefinition::c3d4(connectivity);
        block.add_material(material, "solid", rows);
        PartDefinition part(Tensor({0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.}, {4, 3}));
        part.set_element("tet", block);
        SurfaceDefinition face;
        face.add_group("tet", rows, 2);
        part.set_surface("top", face);
        model.set_part("part", part);
        model.set_instance("body", InstanceDefinition("part"));
    }
    StaticOptions options;
    options.m_worker_devices = {"cpu"};
    FEAController controller(model, options);
    const auto definition = controller.get_definition().clone();
    const auto part = definition.get_part("part");
    const auto material = part.get_element("tet").get_material("solid");
    if (material.get_type() != "LinearElastic" || material.get_linear_elastic_young().copy_to_cpu().at(0) != 1. ||
        part.get_surface("top").get_face(0) != 2 || definition.get_instance("body").get_part_name() != "part")
    {
        throw std::runtime_error("Model lost its definitions");
    }
    const auto solver = controller.get_solver();
    if (solver.get_step_count() != 0)
    {
        throw std::runtime_error("Unexpected initial step");
    }
    const auto settings = solver.get_options();
    controller.set_solver(settings);
    if (controller.get_solver().get_options().m_worker_devices != options.m_worker_devices)
    {
        throw std::runtime_error("Lost worker names");
    }

    const auto pressure = LoadParameters::pressure(Tensor::scalar(2.));
    WorkCondition step("load");
    step.set_load_parameters("p", pressure);
    if (step.get_load_parameters("p").get_pressure().copy_to_cpu().at(0) != 2.)
    {
        throw std::runtime_error("Incorrect load parameter");
    }

    try
    {
        const auto invalid = ElementDefinition::c3d4(std::array<std::int64_t, 3>{0, 1, 2});
        return 1;
    }
    catch (const Error &error)
    {
        if (error.status() != TORCHFEA_INVALID_ARGUMENT || !*error.what())
        {
            throw;
        }
    }
}
