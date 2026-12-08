#include "controller.h"
#include "converters/inp.h"
#include "model_hash.h"
#include "detail/numpy_archive.h"
#include "detail/tensor_graph.h"
#include "detail/serialization.h"

#include <fstream>

#include <stdexcept>

namespace torchfea
{
    FEAController::FEAController(const int64_t p_maximum_iteration) {}

    void FEAController::initialize()
    {
        if (!this->m_assembly)
        {
            throw std::logic_error("FEAController requires an assembly to initialize.");
        }
        this->m_assembly->initialize();
        if (!this->m_solver)
        {
            throw std::logic_error("FEAController requires a solver to initialize.");
        }
        this->m_solver->initialize(this->m_assembly);
    }

    std::vector<torch::Tensor> FEAController::GC2RGC(const torch::Tensor &p_GC) const
    {
        if (!this->m_assembly)
        {
            throw std::logic_error("FEAController requires an assembly to reconstruct coordinates.");
        }
        return this->m_assembly->_GC2RGC(p_GC);
    }

    torch::Tensor FEAController::RGC2GC(const std::vector<torch::Tensor> &p_RGC) const
    {
        if (!this->m_assembly)
        {
            throw std::logic_error("FEAController requires an assembly to collect coordinates.");
        }
        return this->m_assembly->_RGC2GC(p_RGC);
    }

    void FEAController::set_work_conditions(const WorkCondition &p_work_conditions)
    {
        if (!this->m_assembly)
        {
            throw std::logic_error("FEAController requires an assembly to set work conditions.");
        }
        this->m_assembly->set_work_conditions(p_work_conditions);
    }
    std::string FEAController::get_model_hash() const
    {
        this->m_model_hash = controller_model_hash(*this);
        return this->m_model_hash;
    }
    std::string FEAController::get_result_compatibility_hash() const
    {
        return controller_result_compatibility_hash(*this);
    }
    std::string FEAController::model_hash() const
    {
        return this->get_model_hash();
    }
    std::shared_ptr<BaseResult> FEAController::solve(const torch::Tensor &p_GC0, const bool p_if_initialize,
                                                     const bool p_need_jacobian)
    {
        const auto model_hash = this->get_model_hash();
        const auto result_compatibility_hash = this->get_result_compatibility_hash();
        if (p_if_initialize)
        {
            this->initialize();
        }
        else
        {
            if (!this->m_assembly)
            {
                throw std::logic_error("FEAController requires an assembly to solve.");
            }
            this->m_assembly->define_required_DoFs();
        }
        if (!this->m_solver)
        {
            throw std::logic_error("FEAController requires a solver to solve.");
        }
        const auto result = this->m_solver->solve(p_GC0, p_need_jacobian);
        if (!result)
        {
            throw std::logic_error("Solver returned no result.");
        }
        result->m_model_hash = model_hash;
        result->m_compatibility_hash = result_compatibility_hash;
        return result;
    }
    void FEAController::change_device(const torch::Device &p_device)
    {
        this->_change_device_recursive(p_device);
    }
    void FEAController::_change_device_recursive(const torch::Device &p_device)
    {
        detail::TensorGraph visited(p_device);
        visited.detach(this->m_assembly);
        if (this->m_assembly)
        {
            this->m_assembly->m_device = p_device;
        }
        visited.detach(this->m_solver);
        if (this->m_solver && this->m_solver->m_assembly)
        {
            visited.detach(this->m_solver->m_assembly);
            this->m_solver->m_assembly->m_device = p_device;
        }
    }
    void FEAController::save_model(const std::filesystem::path &p_path,
                                   const bool p_if_save_source_code) const
    {
        const auto model_hash = this->get_model_hash();
        std::map<std::string, c10::IValue> save_data{{"data", this->_serialize()},
                                                     {"model_hash", model_hash}};
        if (p_if_save_source_code)
        {
            save_data["source_code"] = Serializable::_subclass_source_code();
        }
        detail::savez_compressed(p_path, save_data);
    }
    std::shared_ptr<FEAController> load_model(const std::filesystem::path &p_path)
    {
        const auto loaded = detail::load_npz(p_path);
        const auto &serialized_data = loaded.at("data");
        const auto controller =
            std::dynamic_pointer_cast<FEAController>(Serializable::_deserialize(serialized_data));
        if (!controller || !controller->m_assembly)
        {
            throw std::invalid_argument("The model archive contains no controller assembly.");
        }
        const auto stored_hash = loaded.at("model_hash").toStringRef();
        const auto &assembly = controller->m_assembly;
        for (const auto &[name, part] : assembly->m_parts)
        {
            if (part->m_exterior_surface == "extern" && !part->m_surfaces.contains("extern"))
            {
                std::vector<std::pair<torch::Tensor, int64_t>> boundary;
                for (const auto &key : part->element_names())
                {
                    const auto &element = dynamic_cast<const Element_3D &>(*part->m_elems.at(key));
                    const auto faces = element.extract_boundary_surface_set();
                    boundary.insert(boundary.end(), faces.begin(), faces.end());
                }
                if (!boundary.empty())
                {
                    part->m_surfaces.setitem(part->m_exterior_surface, std::move(boundary));
                }
            }
        }
        if (!controller->m_solver)
        {
            assembly->initialize();
        }
        else
        {
            controller->initialize();
        }
        controller->get_model_hash();
        if (stored_hash.empty())
        {
            throw std::invalid_argument("The model archive contains an empty model hash.");
        }
        return controller;
    }
    void retrieve_source_code(const std::filesystem::path &p_path, const std::filesystem::path &p_path_out)
    {
        const auto loaded = detail::load_npz(p_path);
        if (!loaded.contains("source_code"))
        {
            throw std::invalid_argument("The .npz file does not contain 'source_code' key.");
        }
        const auto source_code = loaded.at("source_code").toGenericDict();
        std::string result;
        for (const auto &item : source_code)
        {
            result += "#========= Source code for " + item.key().toStringRef() + " =========#\n";
            result += item.value().toStringRef() + "\n\n";
        }
        std::ofstream f;
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.open(p_path_out, std::ios::binary);
        f << result;
        f.close();
    }
    inp::FEA_INP FEAController::to_inp(const bool p_nlgeom, const double p_initial_increment,
                                       const double p_minimum_increment, const double p_maximum_increment,
                                       const int64_t p_maximum_increments,
                                       const bool p_native_interactions) const
    {
        return inp::FEA_INP::from_controller(*this, p_nlgeom, p_initial_increment, p_minimum_increment,
                                             p_maximum_increment, p_maximum_increments,
                                             p_native_interactions);
    }
    void FEAController::export_inp(const std::filesystem::path &p_path, const bool p_nlgeom,
                                   const double p_initial_increment, const double p_minimum_increment,
                                   const double p_maximum_increment, const int64_t p_maximum_increments,
                                   const bool p_native_interactions) const
    {
        this->to_inp(p_nlgeom, p_initial_increment, p_minimum_increment, p_maximum_increment,
                     p_maximum_increments, p_native_interactions)
            .write_inp(p_path);
    }
} // namespace torchfea
