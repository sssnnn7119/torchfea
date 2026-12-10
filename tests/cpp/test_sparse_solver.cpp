#include "solver/sparse_solver.h"

#include <cstdlib>
#include <stdexcept>

namespace
{
    /// Checks row order, empty rows and duplicates that cancel to an explicit zero.
    void test_csr_from_coo()
    {
        const auto indices = torch::tensor({{3, 2}, {1, 4}, {3, 0}, {1, 4}, {3, 2}}, torch::kLong).t();
        for (const auto dtype : {at::kFloat, at::kDouble})
        {
            const auto values = torch::tensor({2., 0., 7., 0., 5., 0., -7., 0., 3., 0.}).to(dtype)
                                    .slice(0, 0, 10, 2);
            const auto matrix = torchfea::SparseSolver::from_coo(indices, values, 5).m_matrix;
            TORCH_CHECK(torch::equal(matrix.crow_indices(), torch::tensor({0, 0, 1, 1, 3, 3}, torch::kLong)));
            TORCH_CHECK(torch::equal(matrix.col_indices(), torch::tensor({4, 0, 2}, torch::kLong)));
            TORCH_CHECK(matrix.scalar_type() == dtype);
            TORCH_CHECK(torch::equal(matrix.values(), torch::tensor({0., 5., 5.}).to(dtype)));
        }
        const auto empty = torchfea::SparseSolver::from_coo(torch::empty({2, 0}, torch::kLong),
                                                            torch::empty({0}, torch::kDouble), 0).m_matrix;
        TORCH_CHECK(empty._nnz() == 0 && empty.crow_indices().numel() == 1);
        for (const int count : {4, 6})
        {
            try
            {
                torchfea::SparseSolver::from_coo(indices, torch::ones({count}, torch::kDouble), 5);
            }
            catch (const c10::Error &)
            {
                continue;
            }
            throw std::runtime_error("Accepted mismatched COO index and coefficient counts");
        }
    }

    /// Checks a vector and a block solve with one reusable factorization.
    void test_direct(const std::string &p_backend, const std::string &p_expected_backend = {})
    {
        const auto opts = torch::TensorOptions().dtype(torch::kFloat64);
        const auto indices = torch::tensor({{0, 0, 0, 1, 1}, {0, 0, 1, 0, 1}}, torch::kLong);
        const auto values = torch::tensor({2., 2., 2., 1., 3.}, opts);
        auto factors = torchfea::SparseSolver::from_coo(indices, values, 2, p_backend);
        const auto rhs = torch::tensor({{4., 6.}, {1., 4.}}, opts);
        const auto expected = torch::tensor({{1., 1.}, {0., 1.}}, opts);
        TORCH_CHECK(factors.solve(torch::empty({2, 0}, opts)).size(1) == 0);
        factors.factorize();
        if (!p_expected_backend.empty())
        {
            TORCH_CHECK(factors.get_backend() == p_expected_backend, factors.get_backend(), "; ",
                        torchfea::SparseSolver::pardiso_diagnostic());
        }
        if (p_backend == "pardiso")
        {
            TORCH_CHECK(factors.get_backend() == "pardiso");
        }
        TORCH_CHECK(torch::allclose(factors.solve(rhs), expected));
        TORCH_CHECK(torch::allclose(factors.solve(rhs.select(1, 0).to(torch::kFloat)),
                                    expected.select(1, 0).to(torch::kFloat)));
    }

    /// Checks that an unavailable explicitly requested PARDISO backend reports failure.
    void test_missing_pardiso()
    {
        try
        {
            test_direct("pardiso");
        }
        catch (const std::runtime_error &error)
        {
            TORCH_CHECK(std::string(error.what()).find("PARDISO requires") != std::string::npos);
            return;
        }
        throw std::runtime_error("Explicit PARDISO unexpectedly succeeded");
    }

    /// Exercises both runtimes repeatedly, including delayed parallel initialization.
    void test_pardiso_threading()
    {
        const auto opts = torch::TensorOptions().dtype(torch::kFloat64);
        const auto dense = torch::full({256, 256}, 0.5, opts);
        TORCH_CHECK(torch::isfinite(dense.matmul(dense)).all().item<bool>());
        constexpr int size = 512;
        const auto diagonal = torch::arange(size, torch::kLong);
        const auto edges = torch::arange(size - 1, torch::kLong);
        const auto indices = torch::cat({torch::stack({diagonal, diagonal}),
            torch::stack({edges, edges + 1}), torch::stack({edges + 1, edges})}, 1);
        const auto values = torch::cat({torch::full({size}, 4., opts),
            torch::full({2 * (size - 1)}, -1., opts)});
        const auto expected = torch::ones({size}, opts);
        auto rhs = torch::full({size}, 2., opts);
        rhs[0] = 3.;
        rhs[-1] = 3.;
        for (int iteration = 0; iteration < 40; ++iteration)
        {
            auto solver = torchfea::SparseSolver::from_coo(indices, values, size, "pardiso");
            solver.factorize();
            TORCH_CHECK(solver.get_backend() == "pardiso");
            TORCH_CHECK(torch::allclose(solver.solve(rhs), expected));
            TORCH_CHECK(torch::isfinite(dense.matmul(dense)).all().item<bool>());
        }
        const auto layer = std::getenv("MKL_THREADING_LAYER");
        if (!layer || !*layer)
        {
            TORCH_CHECK(torchfea::SparseSolver::pardiso_diagnostic().find("threading=TBB") != std::string::npos);
        }
    }

    /// Checks Eigen::SparseLU precision selection on real and complex systems.
    void test_sparse_lu_types()
    {
        for (const auto dtype : {at::kFloat, at::kDouble, at::kComplexFloat, at::kComplexDouble})
        {
            auto matrix = torch::tensor({{4., 2.}, {1., 3.}}).to(dtype);
            if (at::isComplexType(dtype))
            {
                matrix = torch::complex(torch::real(matrix), torch::eye(2, torch::real(matrix).options()));
            }
            const auto expected = torch::ones({2, 3}, matrix.options());
            const auto rhs = matrix.matmul(expected);
            torchfea::SparseSolver factors(matrix.to_sparse(), "scipy");
            TORCH_CHECK(torch::allclose(factors.solve(rhs), expected));
        }
    }

    /// Checks the solution and residual in each row of a stiffness matrix with disparate scales.
    void test_sparse_lu_scaled_stiffness()
    {
        const auto opts = torch::TensorOptions().dtype(torch::kFloat64);
        const auto scale = torch::tensor({1e-4, 1., 1e4}, opts);
        const auto stiffness = torch::tensor({{4., -1., 0.}, {-1., 4., -1.}, {0., -1., 4.}}, opts);
        const auto matrix = scale.unsqueeze(1) * stiffness * scale;
        const auto expected = torch::tensor({1., -2., 3.}, opts);
        const auto rhs = matrix.mv(expected);
        torchfea::SparseSolver solver(matrix.to_sparse(), "scipy");
        const auto solution = solver.solve(rhs);
        // The diagonal spans 16 orders of magnitude. Check each row against its own RHS.
        TORCH_CHECK(torch::allclose(solution, expected, 1e-5, 0.), "Solution: ", solution);
        const auto relative_residual = ((matrix.mv(solution) - rhs) / rhs).abs();
        TORCH_CHECK(relative_residual.max().item<double>() < 1e-8, "Relative residuals: ", relative_residual);
    }

    /// Exercises the Python squared residual threshold, zero RHS and multi-column initial guess.
    void test_cg()
    {
        const auto opts = torch::TensorOptions().dtype(torch::kFloat64);
        auto solver = torchfea::SparseSolver::from_coo(
            torch::tensor({{0, 0, 0, 1, 1}, {0, 0, 1, 0, 1}}, torch::kLong),
            torch::tensor({2., 2., 1., 1., 3.}, opts), 2, "cg");
        const auto expected = torch::tensor({{2., 1., 0.}, {3., 0., 0.}}, opts);
        const auto rhs = torch::tensor({{11., 4., 0.}, {11., 1., 0.}}, opts);
        auto guess = expected.clone();
        guess.select(1, 0).zero_();
        solver.factorize();
        TORCH_CHECK(torch::allclose(solver.solve(rhs, guess, 1e-20, 2), expected));
        TORCH_CHECK(torch::allclose(solver.solve(rhs, guess, 0., 0), guess));
        TORCH_CHECK(solver.solve(rhs.slice(1, 0, 0)).size(1) == 0);
        const auto b = torch::tensor({1., 2.}, opts);
        const auto first = b * b.dot(b) / b.dot(torch::tensor({6., 7.}, opts));
        TORCH_CHECK(torch::allclose(solver.solve(b, {}, 0.1), first));
    }
}

/// Runs the native direct and iterative sparse solver regression cases.
int main(int p_argc, char **p_argv)
{
    if (p_argc == 2)
    {
        if (std::string(p_argv[1]) == "missing-pardiso")
        {
            test_missing_pardiso();
            test_direct("auto", "sparselu");
            return 0;
        }
        test_direct(p_argv[1]);
        return 0;
    }
    test_csr_from_coo();
    const auto require_pardiso = std::getenv("TORCHFEA_REQUIRE_PARDISO");
    if (require_pardiso && std::string(require_pardiso) == "1")
    {
        test_pardiso_threading();
        test_direct("pardiso", "pardiso");
        test_direct("auto", "pardiso");
    }
    else
    {
        test_direct("auto");
    }
    test_direct("scipy", "sparselu");
    test_sparse_lu_types();
    test_sparse_lu_scaled_stiffness();
    test_cg();
    return 0;
}
