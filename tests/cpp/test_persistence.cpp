#include "controller.h"
#include "detail/numpy_archive.h"
#include "model/loads/pressure.h"
#include "solver/static/result.h"

#include <torch/csrc/autograd/autograd.h>
#include <fstream>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    TORCH_CHECK(p_argc == 2);
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const std::filesystem::path dir(p_argv[1]);
    auto materials = torchfea::detail::load_npz(dir / "materials.npz");
    for (auto &[name, material] : materials)
    {
        material = Serializable::_deserialize(material)->_serialize();
    }
    torchfea::detail::savez_compressed(dir / "native-materials.npz", materials);
    std::ifstream ids(dir / "ids");
    std::array<std::string, 4> hashes;
    for (auto &hash : hashes)
    {
        ids >> hash;
    }
    std::string expected_error;
    std::ifstream exterior_error(dir / "exterior-error");
    std::getline(exterior_error, expected_error);
    bool rejected_exterior = false;
    try
    {
        load_model(dir / "missing-exterior.npz");
    }
    catch (const std::invalid_argument &error)
    {
        rejected_exterior = expected_error == error.what();
    }
    TORCH_CHECK(rejected_exterior);
    const auto legacy = load_model(dir / "old-model.npz");
    TORCH_CHECK(legacy->get_model_hash() == hashes[0]);
    const auto controller = load_model(dir / "python-model.npz");
    TORCH_CHECK(controller->get_model_hash() == hashes[0], controller->get_model_hash(), " vs ", hashes[0]);
    TORCH_CHECK(controller->get_result_compatibility_hash() == hashes[1]);
    auto load = std::dynamic_pointer_cast<Pressure>(controller->m_assembly->get_load("pressure"));
    const auto design = torch::tensor(.125).requires_grad_();
    load->m_parameters = (design * 2).reshape({1});
    controller->change_device(torch::kCPU);
    TORCH_CHECK(torch::autograd::grad({load->m_parameters.sum()}, {design}).at(0).item<double>() == 2.);
    load->pressure(.05);
    TORCH_CHECK(controller->get_model_hash() == hashes[2]);
    TORCH_CHECK(controller->get_result_compatibility_hash() == hashes[3]);
    controller->save_model(dir / "cpp-model");
    const auto saved = load_model(dir / "cpp-model.npz");
    TORCH_CHECK(saved->get_model_hash() == hashes[2]);
    const auto native = controller->solve({}, false);
    TORCH_CHECK(native->m_converged && native->m_model_hash == hashes[2] &&
                native->m_compatibility_hash == hashes[3]);
    double displacement;
    std::ifstream coordinates(dir / "displacements");
    TORCH_CHECK(coordinates >> displacement);
    TORCH_CHECK(native->m_GC.numel() == 1 && std::abs(native->m_GC.item<double>() - displacement) < 1.e-10);
    retrieve_source_code(dir / "python-model.npz", dir / "source.txt");
    TORCH_CHECK(std::filesystem::file_size(dir / "source.txt") > 1000);
    const auto result = StaticResult::load(dir / "python-result.npz");
    TORCH_CHECK(result->m_GC.equal(torch::tensor({.5, 1.})));
    TORCH_CHECK(!result->m_work_conditions.value().m_load_enabled.at("pressure").has_value());
    TORCH_CHECK(!result->m_converged && result->m_total_time == .25 &&
                result->m_compatibility_hash == "older");
    TORCH_CHECK(!StaticResult::load(dir / "old-result.npz")->m_compatibility_hash);
    TORCH_CHECK(!StaticResult::load(dir / "no-condition.npz")->m_work_conditions.has_value());
    result->m_jacobian["temporary"] = torch::eye(2);
    result->m_if_factorized = true;
    result->m_K_sp = torch::eye(2);
    const auto state = result->getstate();
    TORCH_CHECK(state.m_if_factorized && !state.m_K_sp.defined());
    result->setstate(state);
    TORCH_CHECK(!result->m_if_factorized && result->m_jacobian.contains("temporary"));
    result->save(dir / "cpp-result.npz");
    result->m_model_hash.reset();
    bool failed = false;
    try
    {
        result->save(dir / "invalid.npz");
    }
    catch (const std::invalid_argument &)
    {
        failed = true;
    }
    TORCH_CHECK(failed && !std::filesystem::exists(dir / "invalid.npz"));
}
