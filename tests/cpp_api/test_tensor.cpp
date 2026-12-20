#include <torchfea/tensor.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    /// Require a test condition even when NDEBUG is set.
    /// @param[in] p_passed Expected condition.
    void require(bool p_passed)
    {
        if (!p_passed)
        {
            throw std::runtime_error("Unexpected public tensor result");
        }
    }
}

/// Exercise tensor ownership and graph-preserving operations using only the C SDK.
/// @return Zero on success.
int main()
{
    using torchfea::api::Error;
    using torchfea::api::Tensor;
    static_assert(!std::is_copy_constructible_v<Tensor>);
    static_assert(std::is_nothrow_move_constructible_v<Tensor>);
    static_assert(std::is_nothrow_move_assignable_v<Tensor>);

    const Tensor a({1., 2., 3., 4.}, {2, 2});
    const Tensor b({2., 3.}, {2});
    require(a.numel() == 4 && !a.requires_grad());
    require(a.shape() == std::vector<std::int64_t>{2, 2});
    require((a + b).copy_to_cpu() == std::vector<double>{3., 5., 5., 7.});
    require((a * b).copy_to_cpu() == std::vector<double>{2., 6., 6., 12.});
    const auto value = a.select(0, 1).square().sum().to("cpu");
    require(value.shape().empty() && value.copy_to_cpu() == std::vector<double>{25.});
    const auto reshaped = a.slice(1, 0, 1).reshape({-1});
    require(reshaped.shape() == std::vector<std::int64_t>{2});
    std::array<double, 2> buffer{};
    reshaped.copy_to_cpu(buffer);
    require(buffer == std::array<double, 2>{1., 3.});
    require(Tensor(buffer, {2, 1}).numel() == 2);
    require(Tensor::scalar(7.).reshape({}).copy_to_cpu() == std::vector<double>{7.});
    require(Tensor({}, {2, 0}).copy_to_cpu().empty());

    const auto indices = Tensor::from_indices({0, 1, 9007199254740993LL}, {3});
    const std::array<std::int64_t, 3> expected{0, 1, 9007199254740993LL};
    std::array<std::int64_t, 3> copied{};
    indices.copy_indices_to_cpu(copied);
    require(copied == expected);
    require(Tensor::from_indices(expected, {3}).copy_indices_to_cpu() == indices.copy_indices_to_cpu());

    auto aten = a.to_aten();
    auto imported = Tensor::from_aten(std::move(aten));
    require(!aten && imported.copy_to_cpu() == a.copy_to_cpu());
    Tensor moved(std::move(imported));
    require(!imported && moved);
    Tensor adopted(moved.release());
    require(!moved && adopted);
    {
        auto borrowed = Tensor::borrow(adopted.get());
        require(borrowed.get() == adopted.get());
        try
        {
            (void)borrowed.release();
            require(false);
        }
        catch (const std::logic_error &)
        {
            require(borrowed.get() == adopted.get());
        }
    }
    require(adopted.copy_to_cpu() == a.copy_to_cpu());
    Tensor optional(nullptr);
    require(!optional);
    optional = std::move(adopted);
    require(!adopted && optional);

    try
    {
        (void)Tensor({1.}, {2});
        require(false);
    }
    catch (const Error &error)
    {
        require(error.status() == TORCHFEA_INVALID_ARGUMENT && *error.what());
    }
    try
    {
        a.copy_to_cpu(buffer);
        require(false);
    }
    catch (const Error &error)
    {
        require(error.status() == TORCHFEA_INVALID_ARGUMENT && buffer == std::array<double, 2>{1., 3.});
    }
}
