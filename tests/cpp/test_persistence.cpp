#include "controller.h"
#include "detail/model_types.h"
#include "detail/numpy_archive.h"
#include "model/loads/pressure.h"
#include "solver/static/result.h"

#include <torch/csrc/autograd/autograd.h>
#include <fstream>

namespace
{
    using namespace torchfea;

    class ScaledPressure : public Pressure
    {
      public:
        ScaledPressure(const std::string &p_instance, const std::string &p_surface, double p_pressure, double p_scale)
            : Pressure(p_instance, p_surface, p_pressure), m_scale(p_scale)
        {
        }

        std::vector<torch::Tensor> get_stiffness(const std::vector<torch::Tensor> &p_RGC,
                                                 bool p_if_onlyforce) const override
        {
            auto entries = this->Pressure::get_stiffness(p_RGC, p_if_onlyforce);
            for (size_t i = 1; i < entries.size(); i += 2)
            {
                entries[i] = entries[i] * this->m_scale;
            }
            return entries;
        }

        torch::Tensor get_potential_energy(const std::vector<torch::Tensor> &p_RGC) const override
        {
            return this->Pressure::get_potential_energy(p_RGC) * this->m_scale;
        }

      private:
        double m_scale;

        c10::impl::GenericDict attribute_values() const override
        {
            auto fields = this->Pressure::attribute_values();
            fields.insert("scale", this->_serialize_obj(this->m_scale));
            return fields;
        }
    };

    void check_custom_load(const std::filesystem::path &p_dir)
    {
        const std::string class_name = "Serializable.BaseObj.BaseLoad.ContinuousLoad.Pressure.ScaledPressure";
        bool unknown = false;
        try
        {
            load_model(p_dir / "custom-python.npz");
        }
        catch (const std::invalid_argument &error)
        {
            unknown = std::string(error.what()).find(class_name) != std::string::npos;
        }
        TORCH_CHECK(unknown);
        const auto factory = [](const std::map<std::string, c10::IValue> &p_fields) {
            return std::make_shared<ScaledPressure>(p_fields.at("instance_name").toStringRef(),
                p_fields.at("surface_set").toStringRef(), p_fields.at("_parameters").toTensor().item<double>(),
                p_fields.at("scale").toDouble());
        };
        const std::shared_ptr<BaseLoad> load = std::make_shared<ScaledPressure>("instance", "top", .025, 2.);
        TORCH_CHECK(load->class_name() == "Pressure");
        const auto name = Serializable::register_subclass<ScaledPressure, Pressure>("ScaledPressure", factory);
        TORCH_CHECK(name == class_name && load->class_name() == "ScaledPressure");
        Assembly unnamed;
        TORCH_CHECK(unnamed.add_load(load) == "ScaledPressure-0");
        bool duplicate = false;
        try
        {
            Serializable::register_subclass<ScaledPressure, Pressure>("ScaledPressure", factory);
        }
        catch (const std::invalid_argument &)
        {
            duplicate = true;
        }
        TORCH_CHECK(duplicate);
        const auto model = load_model(p_dir / "custom-python.npz");
        const auto pressure = std::dynamic_pointer_cast<ScaledPressure>(model->m_assembly->get_load("pressure"));
        TORCH_CHECK(pressure && pressure->_get_obj_name() == name);
        std::string hash;
        std::ifstream(p_dir / "custom-hash") >> hash;
        TORCH_CHECK(model->get_model_hash() == hash);
        model->save_model(p_dir / "custom-cpp.npz");
        const auto result = model->solve({}, false);
        double expected;
        std::ifstream displacement(p_dir / "custom-displacement");
        TORCH_CHECK(displacement >> expected);
        TORCH_CHECK(result->m_converged && std::abs(result->m_GC.item<double>() - expected) < 1e-10);
    }
} // namespace

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    TORCH_CHECK(p_argc == 2);
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const std::filesystem::path dir(p_argv[1]);
    {
        std::ofstream names(dir / "builtin-names");
        for (const auto &type : torchfea::detail::builtin_types)
        {
            names << type.m_name << '\n';
        }
    }
    check_custom_load(dir);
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
