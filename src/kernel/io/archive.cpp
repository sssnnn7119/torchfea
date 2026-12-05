#include "io/archive.h"
#include "controller.h"
#include "source.hpp"
#include <zip.h>
#include <bit>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>

namespace torchfea
{
    namespace
    {
        using Fields = std::map<std::string, std::string>;
        /// Encodes a NumPy array with a version-one header.
        /// @param[in] p_dtype NumPy descriptor including byte order.
        /// @param[in] p_shape Shape tuple contents, in row-major order.
        /// @param[in] p_bytes Raw array payload.
        /// @return Encoded NPY record.
        std::string npy(std::string_view p_dtype, std::string p_shape, std::string_view p_bytes)
        {
            std::string header = "{'descr': '" + std::string(p_dtype) +
                                 "', 'fortran_order': False, 'shape': (" + p_shape + "), }";
            header.append((64 - (11 + header.size()) % 64) % 64, ' ');
            header += '\n';
            std::string result = "\x93NUMPY\x01";
            result.push_back(0);
            result.push_back(static_cast<char>(header.size() % 256));
            result.push_back(static_cast<char>(header.size() / 256));
            return result + header + std::string(p_bytes);
        }
        /// Encodes a byte array without Python object serialization.
        /// @param[in] p_data Contiguous values in storage order.
        /// @return Encoded NPY record.
        std::string byte_array(std::string_view p_data)
        {
            return npy("|u1", std::to_string(p_data.size()) + ",", p_data);
        }
        /// Encodes contiguous double or Cartesian point storage.
        /// @param[in] p_data Contiguous values in storage order.
        /// @param[in] p_shape Shape tuple contents, in row-major order.
        /// @return Encoded NPY record.
        template <class Value> std::string doubles(std::span<const Value> p_data, std::string p_shape)
        {
            const std::string_view dtype = std::endian::native == std::endian::little ? "<f8" : ">f8";
            const auto bytes = std::as_bytes(p_data);
            std::string storage(bytes.size(), 0);
            std::transform(bytes.begin(), bytes.end(), storage.begin(),
                           [](std::byte p_byte) { return static_cast<char>(p_byte); });
            return npy(dtype, p_shape, storage);
        }
        /// Writes named arrays and commits the ZIP archive.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @param[in] p_fields Mapping of array names to NPY records.
        void save(const std::filesystem::path &p_path, const Fields &p_fields)
        {
            std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
                zip_open(p_path.string().c_str(), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
            if (!archive)
            {
                throw std::runtime_error("Cannot create " + p_path.string());
            }
            for (const auto &[name, bytes] : p_fields)
            {
                std::unique_ptr<zip_source_t, decltype(&zip_source_free)> source(
                    zip_source_buffer(archive.get(), bytes.data(), bytes.size(), 0), zip_source_free);
                if (!source ||
                    zip_file_add(archive.get(), (name + ".npy").c_str(), source.get(), 0) < 0)
                {
                    throw std::runtime_error(zip_strerror(archive.get()));
                }
                source.release(); // libzip owns the successfully appended entry.
            }
            if (zip_close(archive.get()) < 0)
            {
                throw std::runtime_error(zip_strerror(archive.get()));
            }
            archive.release(); // zip_close released the archive.
        }
        /// Reads the byte payload from a model input entry.
        /// @param[in] p_archive Open model archive borrowed for this read.
        /// @param[in] p_name Name of the archive entry.
        /// @return UTF-8 archive payload.
        std::string read_bytes(zip_t &p_archive, const std::string &p_name)
        {
            zip_stat_t stat;
            if (zip_stat(&p_archive, p_name.c_str(), 0, &stat) < 0)
            {
                throw std::runtime_error(std::string("Missing ") + p_name);
            }
            std::unique_ptr<zip_file_t, decltype(&zip_fclose)> file(
                zip_fopen(&p_archive, p_name.c_str(), 0), zip_fclose);
            if (!file)
            {
                throw std::runtime_error(zip_strerror(&p_archive));
            }
            std::string bytes(stat.size, '\0');
            const auto got = zip_fread(file.get(), bytes.data(), stat.size);

            if (got < 0 || size_t(got) != bytes.size() || bytes.size() < 10 ||
                bytes.substr(0, 6) != "\x93NUMPY")
            {
                throw std::runtime_error("Invalid model NPZ field");
            }
            size_t offset =
                10 + static_cast<unsigned char>(bytes[8]) + 256 * static_cast<unsigned char>(bytes[9]);
            return bytes.substr(offset);
        }
    } // namespace
    void save_model_archive(const FEAController &p_model, const std::filesystem::path &p_path,
                            bool p_include_source)
    {
        std::ostringstream output_stream;
        output_stream << std::setprecision(17) << "solver " << p_model.m_solver.m_tolerance << ' '
                      << p_model.m_solver.m_max_iterations << '\n';
        for (auto &pressure : p_model.m_assembly.m_loads)
        {
            output_stream << "pressure " << std::quoted(pressure.m_instance) << ' '
                          << std::quoted(pressure.m_surface) << ' ' << pressure.m_value << ' '
                          << std::quoted(pressure.m_name) << '\n';
        }
        for (auto &boundary : p_model.m_assembly.m_boundaries)
        {
            output_stream << "boundary " << std::quoted(boundary.m_instance) << ' '
                          << std::quoted(boundary.m_node_set) << '\n';
        }
        for (auto &reference : p_model.m_assembly.m_reference_points)
        {
            output_stream << "rp " << reference.m_location[0] << ' ' << reference.m_location[1] << ' '
                          << reference.m_location[2] << '\n';
        }
        for (auto &couple : p_model.m_assembly.m_constraints)
        {
            output_stream << "couple " << std::quoted(couple.m_instance) << ' '
                          << std::quoted(couple.m_node_set) << ' ' << couple.m_reference_point << '\n';
        }
        Fields fields{{"input", byte_array(p_model.m_input.m_text)},
                      {"setup", byte_array(output_stream.str())}};
        if (p_include_source)
        {
            fields["source_code"] = byte_array(kernel_source());
        }
        save(p_path, fields);
    }
    FEAController load_model_archive(const std::filesystem::path &p_path)
    {
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard);
        if (!archive)
        {
            throw std::runtime_error("Cannot open " + p_path.string());
        }
        auto controller = FEAController::from_inp({read_bytes(*archive, "input.npy")});
        std::istringstream input_stream(read_bytes(*archive, "setup.npy"));
        for (std::string key; input_stream >> key;)
        {
            if (key == "solver")
            {
                input_stream >> controller.m_solver.m_tolerance >> controller.m_solver.m_max_iterations;
            }
            else if (key == "pressure")
            {
                Pressure pressure;
                input_stream >> std::quoted(pressure.m_instance) >> std::quoted(pressure.m_surface) >>
                    pressure.m_value >> std::quoted(pressure.m_name);
                controller.m_assembly.m_loads.push_back(pressure);
            }
            else if (key == "boundary")
            {
                BoundaryCondition boundary;
                input_stream >> std::quoted(boundary.m_instance) >> std::quoted(boundary.m_node_set);
                controller.m_assembly.m_boundaries.push_back(boundary);
            }
            else if (key == "rp")
            {
                ReferencePoint reference;
                for (auto &coordinate : reference.m_location)
                {
                    input_stream >> coordinate;
                }
                controller.m_assembly.m_reference_points.push_back(reference);
            }
            else if (key == "couple")
            {
                Couple couple;
                input_stream >> std::quoted(couple.m_instance) >> std::quoted(couple.m_node_set) >>
                    couple.m_reference_point;
                controller.m_assembly.m_constraints.push_back(couple);
            }
            else
            {
                throw std::runtime_error("Unknown archived object " + key);
            }
            if (!input_stream)
            {
                throw std::runtime_error("Invalid archived " + key);
            }
        }
        return controller;
    }
    void save_result_archive(const StaticResult &p_result, const std::filesystem::path &p_path)
    {
        Fields fields{
            {"GC", doubles(std::span(p_result.m_generalized_coordinates),
                           std::to_string(p_result.m_generalized_coordinates.size()) + ",")},
            {"displacement", doubles(std::span(p_result.m_displacement),
                                     std::to_string(p_result.m_displacement.size()) + ", 3")},
            {"energy", doubles(std::span<const double>(std::array{p_result.m_energy}), "")},
            {"residual", doubles(std::span<const double>(std::array{p_result.m_residual}), "")},
            {"pressures", doubles(std::span(p_result.m_pressures),
                                  std::to_string(p_result.m_pressures.size()) + ",")},
            {"total_time", doubles(std::span<const double>(std::array{p_result.m_total_time}), "")},
            {"converged", npy("|b1", "", std::string(1, 1))}};
        torchfea::save(p_path, fields);
    }
} // namespace torchfea
