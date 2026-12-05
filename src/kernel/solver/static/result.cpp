#include "solver/static/result.h"
#include "io/archive.h"
namespace torchfea
{
    void StaticResult::save(const std::filesystem::path &p_path) const
    {
        save_result_archive(*this, p_path);
    }
} // namespace torchfea
