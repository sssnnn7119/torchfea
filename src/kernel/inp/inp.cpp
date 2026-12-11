#include "inp/inp.h"

#include "controller.h"
#include "inp/import.h"
#include "inp/parse.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace torchfea::inp
{
    FeaInp::FeaInp(RecordList p_content) : m_content(std::move(p_content))
    {
    }

    RecordList &FeaInp::get_content()
    {
        return this->m_content;
    }

    const RecordList &FeaInp::get_content() const
    {
        return this->m_content;
    }

    FeaInp FeaInp::from_inp(const std::filesystem::path &p_path)
    {
        std::ifstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        return FeaInp(text::parse(source));
    }

    std::map<std::string, std::shared_ptr<torchfea::Part>> FeaInp::to_parts() const
    {
        return import_parts(this->m_content);
    }

    std::unique_ptr<FEAController> FeaInp::to_controller(const bool p_create_instance,
                                                         const StaticOptions p_options,
                                                         const torch::Device p_device) const
    {
        auto parts = this->to_parts();
        AssemblyDefinition definition;
        if (p_create_instance)
        {
            for (const auto &[name, part] : parts)
            {
                definition.m_instances.emplace(name, std::pair{std::make_unique<InstanceDefinition>(part),
                                                               std::make_unique<InstanceParameters>()});
            }
        }
        return std::make_unique<FEAController>(std::move(definition), std::move(parts), p_options, p_device);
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
}  // namespace torchfea::inp
