#include "solver/static/result.h"
#include "io/archive.h"
#include "solver/static/pressure_adjoint.h"
namespace torchfea
{
    void StaticResult::save(const std::filesystem::path &p_path) const
    {
        save_result_archive(*this, p_path);
    }
    std::vector<double> StaticResult::pressure_vjp(const std::vector<Point> &p_seed) const
    {
        if (!m_adjoint || p_seed.size() != m_displacement.size())
        {
            throw std::invalid_argument("Missing adjoint or seed size mismatch");
        }
        Vector nodal_gradient(p_seed.size() * 3);
        for (size_t node = 0; node < p_seed.size(); ++node)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                nodal_gradient[3 * node + axis] = p_seed[node][axis];
            }
        }
        const Vector reduced_gradient = m_adjoint->m_map.transpose() * nodal_gradient;
        // The exact Hessian of this conservative pressure potential is symmetric.
        const Vector adjoint_solution = m_adjoint->m_solver.solve(reduced_gradient);
        const Vector pressure_gradient = -m_adjoint->m_load_derivative.transpose() * adjoint_solution;
        return {pressure_gradient.begin(), pressure_gradient.end()};
    }
} // namespace torchfea
