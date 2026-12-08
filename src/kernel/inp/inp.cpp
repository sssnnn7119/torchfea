#include "inp.h"
#include "converters/inp.h"

#include "detail/inp_text.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>

namespace torchfea::inp
{
    namespace
    {
        std::vector<std::string> splitlines(const std::string &p_text)
        {
            std::vector<std::string> lines;
            for (size_t start = 0; start < p_text.size();)
            {
                auto end = p_text.find_first_of("\r\n\v\f\x1c\x1d\x1e", start);
                if (end == p_text.npos)
                {
                    end = p_text.size();
                }
                else if (p_text[end++] == '\r' && end < p_text.size() && p_text[end] == '\n')
                {
                    ++end;
                }
                lines.push_back(p_text.substr(start, end - start));
                start = end;
            }
            return lines;
        }

        bool keyword_line(const std::string &p_line)
        {
            const auto line = detail::trim(p_line);
            return line.starts_with('*') && !line.starts_with("**");
        }

        bool continuation(const std::string &p_header, const std::string &p_line)
        {
            const auto line = detail::trim(p_line);
            return detail::trim(p_header).ends_with(',') && !line.empty() &&
                   ((line[0] >= 'a' && line[0] <= 'z') || (line[0] >= 'A' && line[0] <= 'Z'));
        }

        std::vector<std::string> label_strings(const torch::Tensor &p_labels)
        {
            const auto labels = p_labels.to(torch::kCPU, torch::kLong);
            const auto entries = labels.accessor<int64_t, 1>();
            std::vector<std::string> result;
            for (int64_t i = 0; i < labels.numel(); ++i)
            {
                result.push_back(std::to_string(entries[i]));
            }
            return result;
        }
    } // namespace

    torch::Tensor Parts::nodes() const
    {
        std::vector<torch::Tensor> blocks;
        for (const auto &block : this->m_node_blocks)
        {
            blocks.push_back(torch::column_stack({block->m_labels - 1, block->m_coordinates}));
        }
        return blocks.empty() ? torch::empty({0, 4}, torch::kDouble) : torch::cat(blocks);
    }

    torch::Tensor Parts::node_set_labels(const std::string &p_name) const
    {
        return _set_labels(p_name, this->m_node_sets);
    }
    torch::Tensor Parts::element_set_labels(const std::string &p_name) const
    {
        return _set_labels(p_name, this->m_element_sets);
    }
    template <class T>
    torch::Tensor Parts::_set_labels(const std::string &p_name, const std::vector<std::shared_ptr<T>> &p_sets,
                                     const std::vector<std::string> &p_visiting)
    {
        if (std::find(p_visiting.begin(), p_visiting.end(), p_name) != p_visiting.end())
        {
            throw std::invalid_argument("Cyclic set reference: " + p_name);
        }
        std::set<int64_t> members;
        const auto extend = [&members](const torch::Tensor &p_labels) {
            const auto labels = p_labels.accessor<int64_t, 1>();
            for (int64_t i = 0; i < p_labels.numel(); ++i)
            {
                members.insert(labels[i]);
            }
        };
        for (const auto &block : p_sets)
        {
            if (block->m_name != p_name)
            {
                continue;
            }
            if (block->m_generate)
            {
                extend(block->numeric_labels());
            }
            else
            {
                for (const auto &member : block->m_members)
                {
                    if (!member.empty() && member.find_first_not_of("0123456789") == member.npos)
                    {
                        members.insert(detail::integer(member));
                    }
                    else
                    {
                        auto visiting = p_visiting;
                        visiting.push_back(p_name);
                        extend(_set_labels(member, p_sets, visiting));
                    }
                }
            }
        }
        return torch::tensor(std::vector<int64_t>(members.begin(), members.end()), torch::kLong);
    }

    void Assembly::read(const std::vector<std::string> &p_origin_data, const int64_t p_ind)
    {
        std::string text;
        const int64_t size = static_cast<int64_t>(p_origin_data.size());
        for (int64_t i = std::max<int64_t>(0, p_ind < 0 ? size + p_ind : p_ind); i < size; ++i)
        {
            const auto &line = p_origin_data[i];
            text += line.ends_with('\n') || line.ends_with('\r') ? line : line + "\n";
        }
        const auto model = FEA_INP::from_text(text);
        *this = model.m_assemble;
    }

    void Assembly::write_inp(std::ostream &p_stream) const
    {
        FEA_INP model;
        model.m_records.push_back(std::make_shared<AssemblyDefinition>(this->m_name));
        for (const auto &instance : this->m_instances)
        {
            model.m_records.push_back(instance);
            model.m_records.push_back(std::make_shared<RawRecord>("END INSTANCE", "*End Instance\n"));
        }
        model.m_records.insert(model.m_records.end(), this->m_node_blocks.begin(), this->m_node_blocks.end());
        model.m_records.insert(model.m_records.end(), this->m_node_sets.begin(), this->m_node_sets.end());
        model.m_records.insert(model.m_records.end(), this->m_element_sets.begin(),
                               this->m_element_sets.end());
        model.m_records.insert(model.m_records.end(), this->m_surfaces.begin(), this->m_surfaces.end());
        model.m_records.push_back(std::make_shared<RawRecord>("END ASSEMBLY", "*End Assembly\n"));
        p_stream << model.to_text();
    }

    FEA_INP FEA_INP::from_text(const std::string &p_text)
    {
        FEA_INP model;
        model.read_text(p_text);
        return model;
    }
    void FEA_INP::read_text(const std::string &p_text)
    {
        this->m_records.clear();
        this->m_preamble.clear();
        auto lines = splitlines(p_text);
        if (!lines.empty() && lines.front().starts_with("\xef\xbb\xbf"))
        {
            this->m_preamble = "\xef\xbb\xbf";
            lines.front().erase(0, 3);
        }
        size_t index = 0;
        while (index < lines.size())
        {
            if (!keyword_line(lines[index]))
            {
                this->m_preamble += lines[index++];
                continue;
            }
            auto header = lines[index++];
            while (index < lines.size() && continuation(header, lines[index]))
            {
                header += lines[index++];
            }
            std::vector<std::string> data;
            while (index < lines.size() && !keyword_line(lines[index]))
            {
                data.push_back(std::move(lines[index++]));
            }
            this->m_records.push_back(_parse_record(header, data));
        }
        this->refresh_views();
    }

    void FEA_INP::append_line(const std::string &p_line)
    {
        const auto line = detail::trim(p_line);
        if (keyword_line(line))
        {
            const auto name = line.substr(1, line.find(',') == line.npos ? line.npos : line.find(',') - 1);
            this->m_records.push_back(std::make_shared<RawRecord>(detail::upper(detail::trim(name)), p_line));
        }
        else if (!this->m_records.empty())
        {
            const auto last = std::dynamic_pointer_cast<RawRecord>(this->m_records.back());
            if (!last)
            {
                if (line.starts_with("**"))
                {
                    this->m_records.push_back(std::make_shared<RawRecord>("COMMENT", p_line));
                }
                else
                {
                    throw std::invalid_argument("Data lines must follow a keyword record.");
                }
            }
            else
            {
                last->m_text += p_line;
            }
        }
        else
        {
            this->m_preamble += p_line;
        }
    }

    void FEA_INP::refresh_views()
    {
        std::vector<std::shared_ptr<InpRecord>> promoted;
        for (auto record : this->m_records)
        {
            if (!record)
            {
                throw std::invalid_argument("Expected an INP record.");
            }
            if (const auto raw = std::dynamic_pointer_cast<RawRecord>(record))
            {
                if (raw->m_keyword_name == "COMMENT")
                {
                    promoted.push_back(record);
                    continue;
                }
                const auto lines = splitlines(raw->m_text);
                auto header = lines.at(0);
                size_t index = 1;
                while (index < lines.size() && continuation(header, lines[index]))
                {
                    header += lines[index++];
                }
                record = _parse_record(header, {lines.begin() + index, lines.end()});
            }
            promoted.push_back(record);
        }
        this->m_records = std::move(promoted);
        this->m_part.clear();
        this->m_material.clear();
        this->m_steps.clear();
        this->m_assemble = Assembly{};
        this->m_mesh = Parts{"Global"};
        Parts *part = nullptr;
        Materials *material = nullptr;
        Steps *step = nullptr;
        bool in_assembly = false;
        for (const auto &record : this->m_records)
        {
            if (const auto definition = std::dynamic_pointer_cast<PartDefinition>(record))
            {
                part = &this->m_part.emplace_back(Parts{definition->m_name});
                material = nullptr;
            }
            else if (record->keyword() == "END PART")
            {
                part = nullptr;
            }
            else if (const auto definition = std::dynamic_pointer_cast<AssemblyDefinition>(record))
            {
                this->m_assemble.m_name = definition->m_name;
                in_assembly = true;
                material = nullptr;
            }
            else if (record->keyword() == "END ASSEMBLY")
            {
                in_assembly = false;
            }
            else if (const auto definition = std::dynamic_pointer_cast<MaterialDefinition>(record))
            {
                material = &this->m_material.emplace_back(Materials{definition->m_name});
            }
            else if (const auto definition = std::dynamic_pointer_cast<StepDefinition>(record))
            {
                step = &this->m_steps.emplace_back(Steps{definition->m_name, definition});
                material = nullptr;
            }
            else if (record->keyword() == "END STEP")
            {
                step = nullptr;
            }
            else if (const auto elastic = std::dynamic_pointer_cast<Elastic>(record); material && elastic)
            {
                material->m_elastic = elastic;
            }
            else if (const auto hyperelastic = std::dynamic_pointer_cast<Hyperelastic>(record);
                     material && hyperelastic)
            {
                material->m_hyperelastic = hyperelastic;
            }
            else if (const auto density = std::dynamic_pointer_cast<Density>(record); material && density)
            {
                material->m_density = density;
            }
            else if (const auto instance = std::dynamic_pointer_cast<Instance>(record))
            {
                this->m_assemble.m_instances.push_back(instance);
            }
            else if (step)
            {
                if (const auto value = std::dynamic_pointer_cast<Static>(record))
                {
                    step->m_static = value;
                }
                else if (const auto value = std::dynamic_pointer_cast<Boundary>(record))
                {
                    step->m_boundaries.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<ConcentratedLoad>(record))
                {
                    step->m_concentrated_loads.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<SurfaceLoad>(record))
                {
                    step->m_surface_loads.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<DistributedLoad>(record))
                {
                    step->m_distributed_loads.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<Output>(record))
                {
                    step->m_outputs.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<NodeOutput>(record))
                {
                    step->m_node_outputs.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<ElementOutput>(record))
                {
                    step->m_element_outputs.push_back(value);
                }
                else
                {
                    step->m_other_records.push_back(record);
                }
            }
            else
            {
                auto &target = part ? *part : this->m_mesh;
                if (const auto value = std::dynamic_pointer_cast<Nodes>(record))
                {
                    target.m_node_blocks.push_back(value);
                    if (in_assembly)
                    {
                        this->m_assemble.m_node_blocks.push_back(value);
                    }
                }
                else if (const auto value = std::dynamic_pointer_cast<Elements>(record))
                {
                    target.m_elements.push_back(value);
                }
                else if (const auto value = std::dynamic_pointer_cast<ElementSet>(record))
                {
                    target.m_element_sets.push_back(value);
                    if (in_assembly)
                    {
                        this->m_assemble.m_element_sets.push_back(value);
                    }
                }
                else if (const auto value = std::dynamic_pointer_cast<NodeSet>(record))
                {
                    target.m_node_sets.push_back(value);
                    if (in_assembly)
                    {
                        this->m_assemble.m_node_sets.push_back(value);
                    }
                }
                else if (const auto value = std::dynamic_pointer_cast<Surface>(record))
                {
                    target.m_surfaces.push_back(value);
                    if (in_assembly)
                    {
                        this->m_assemble.m_surfaces.push_back(value);
                    }
                }
                else if (const auto value = std::dynamic_pointer_cast<SolidSection>(record))
                {
                    target.m_sections.push_back(value);
                }
            }
        }
        for (size_t i = 0; i <= this->m_part.size(); ++i)
        {
            auto &target = i < this->m_part.size() ? this->m_part[i] : this->m_mesh;
            for (const auto &block : target.m_node_blocks)
            {
                if (block->m_node_set && !block->m_node_set->empty())
                {
                    target.m_node_sets.push_back(
                        std::make_shared<NodeSet>(*block->m_node_set, label_strings(block->m_labels)));
                }
            }
            for (const auto &block : target.m_elements)
            {
                if (block->m_element_set && !block->m_element_set->empty())
                {
                    target.m_element_sets.push_back(
                        std::make_shared<ElementSet>(*block->m_element_set, label_strings(block->m_labels)));
                }
            }
        }
    }

    std::vector<std::shared_ptr<InpRecord>> FEA_INP::find(const std::string &p_keyword) const
    {
        const auto keyword = detail::upper(p_keyword);
        std::vector<std::shared_ptr<InpRecord>> result;
        for (const auto &record : this->m_records)
        {
            if (record->keyword() == keyword)
            {
                result.push_back(record);
            }
        }
        return result;
    }
    std::string FEA_INP::to_text() const
    {
        std::string text = this->m_preamble;
        for (const auto &record : this->m_records)
        {
            text += record->to_text();
        }
        return text;
    }
    void FEA_INP::read_inp(const std::filesystem::path &p_path)
    {
        std::ifstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        this->read_text({std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()});
        this->m_source_path = std::filesystem::weakly_canonical(std::filesystem::absolute(p_path));
    }
    void FEA_INP::write_inp(const std::filesystem::path &p_path) const
    {
        const auto text = this->to_text();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.close();
    }
    FEA_INP FEA_INP::from_controller(const FEAController &p_controller, const bool p_nlgeom,
                                     const double p_initial_increment, const double p_minimum_increment,
                                     const double p_maximum_increment, const int64_t p_maximum_increments,
                                     const bool p_native_interactions)
    {
        return controller_to_inp(p_controller, p_nlgeom, p_initial_increment, p_minimum_increment,
                                 p_maximum_increment, p_maximum_increments, p_native_interactions);
    }
} // namespace torchfea::inp
