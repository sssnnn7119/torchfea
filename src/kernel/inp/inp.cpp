#include "inp/inp.h"

#include "controller.h"
#include "inp/export.h"
#include "inp/import.h"
#include "inp/parse.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace torchfea::inp
{
    FeaInp FeaInp::from_controller(const FEAController &p_controller, const bool p_nlgeom,
                                   const double p_initial_increment, const double p_minimum_increment,
                                   const double p_maximum_increment, const int64_t p_maximum_increments,
                                   const bool p_native_interactions)
    {
        return FeaInp(export_controller(p_controller, p_nlgeom, p_initial_increment, p_minimum_increment,
                                        p_maximum_increment, p_maximum_increments, p_native_interactions));
    }

    FeaInp FeaInp::from_inp(const std::filesystem::path &p_path)
    {
        std::ifstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        return FeaInp(text::parse(source));
    }

    std::shared_ptr<PartDefinition> FeaInp::to_part(const std::string &p_name) const
    {
        return import_part(this->m_content, p_name);
    }

    std::unique_ptr<FEAController> FeaInp::to_controller(const bool p_create_instance) const
    {
        return import_controller(this->m_content, p_create_instance);
    }

    void FeaInp::to_inp(const std::filesystem::path &p_path) const
    {
        const auto source = this->m_content.to_text();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        file.write(source.data(), static_cast<std::streamsize>(source.size()));
        file.close();
    }

    FeaInp::FeaInp(RecordList p_content) : m_content(std::move(p_content))
    {
    }
}  // namespace torchfea::inp
