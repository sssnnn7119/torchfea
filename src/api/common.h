#pragma once

#include "torchfea.h"

#include "controller.h"
#include "part/elements/dimension3/element_energy.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// Resolves the current solver even after the controller replaces it.
struct torchfea_handle_static_implicit_solver
{
    torchfea::FEAController &m_controller; ///< Owner of the configured solver.
};

struct torchfea_handle_fea_controller
{
    std::shared_ptr<torchfea::FEAController> m_value;
    torchfea_handle_static_implicit_solver m_solver{*m_value}; ///< Borrowed solver view.
};

struct torchfea_handle_tensor
{
    torch::Tensor m_value;
};

struct torchfea_handle_load_parameters
{
    std::shared_ptr<const torchfea::LoadParameters> m_value;
};

struct torchfea_handle_work_condition
{
    torchfea::WorkCondition m_value;
};

struct torchfea_handle_static_result
{
    torchfea::StaticResult m_value;
    std::string m_device = this->m_value.m_execution_device.str();
};

struct torchfea_handle_material_definition
{
    std::shared_ptr<const torchfea::MaterialDefinition> m_value;
};

struct torchfea_handle_element_energy_definition
{
    std::shared_ptr<const torchfea::ElementEnergyDefinition> m_value;
};

struct torchfea_handle_element_definition
{
    std::shared_ptr<const torchfea::ElementDefinition> m_value;
    std::weak_ptr<torchfea::ElementDefinition> m_editable{};
};

struct torchfea_handle_part_definition
{
    torchfea::PartDefinition m_value;
};

struct torchfea_handle_instance_definition
{
    std::shared_ptr<const torchfea::InstanceDefinition> m_value;
};

struct torchfea_handle_reference_point_definition
{
    std::shared_ptr<const torchfea::ReferencePointDefinition> m_value;
};

struct torchfea_handle_load_definition
{
    std::shared_ptr<const torchfea::LoadDefinition> m_value;
};

struct torchfea_handle_constraint_definition
{
    std::shared_ptr<const torchfea::ConstraintDefinition> m_value;
};

struct torchfea_handle_boundary_definition
{
    std::shared_ptr<const torchfea::BoundaryDefinition> m_value;
};

namespace torchfea::detail
{
    /// One diagnostic buffer for every thread across all C API entry points.
    extern thread_local char last_error[4096];

    struct CallbackError : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    /// Stores a diagnostic in the calling thread's fixed-size buffer.
    /// @param[in] p_status Status to preserve.
    /// @param[in] p_message Message copied before the exception is released.
    /// @return The supplied error status.
    torchfea_status fail(torchfea_status p_status, const char *p_message) noexcept;

    /// Translates exceptions into C status codes and publishes the current diagnostic.
    /// @param[in] p_action Operation invoked at the C ABI boundary.
    /// @return TORCHFEA_OK on success or the translated exception status.
    template <class F> torchfea_status invoke_api(F &&p_action) noexcept
    {
        last_error[0] = '\0';
        try
        {
            p_action();
            last_error[0] = '\0';
            return TORCHFEA_OK;
        }
        catch (const CallbackError &error)
        {
            return fail(TORCHFEA_CALLBACK_ERROR, error.what());
        }
        catch (const std::bad_alloc &error)
        {
            return fail(TORCHFEA_OUT_OF_MEMORY, error.what());
        }
        catch (const std::invalid_argument &error)
        {
            return fail(TORCHFEA_INVALID_ARGUMENT, error.what());
        }
        catch (const std::out_of_range &error)
        {
            return fail(TORCHFEA_OUT_OF_RANGE, error.what());
        }
        catch (const std::ios_base::failure &error)
        {
            return fail(TORCHFEA_IO_ERROR, error.what());
        }
        catch (const std::filesystem::filesystem_error &error)
        {
            return fail(TORCHFEA_IO_ERROR, error.what());
        }
        catch (const c10::Error &error)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, error.what_without_backtrace());
        }
        catch (const std::exception &error)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, error.what());
        }
        catch (...)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, "Unknown C++ exception.");
        }
    }

    /// Checks a caller-supplied precondition before accessing native objects.
    /// @param[in] p_valid Whether the input is valid.
    /// @param[in] p_message Diagnostic for an invalid argument.
    void require(bool p_valid, const char *p_message);

    /// @param[in] p_value Required C pointer.
    /// @return Native object borrowed for the duration of the operation.
    template <class T> T &required(T *p_value)
    {
        require(p_value != nullptr, "A required pointer is NULL.");
        return *p_value;
    }

    /// Initializes one output slot and publishes its value on success.
    /// @param[out] p_out Destination, zeroed on failure.
    /// @param[in] p_action Function producing the output value.
    /// @return Status of the operation.
    template <class T, class F> torchfea_status output(T *p_out, F &&p_action) noexcept
    {
        return invoke_api(
            [&]
            {
                required(p_out) = T{};
                *p_out = p_action();
            });
    }

    /// Borrows a child component, preserving its const qualification at the C boundary.
    /// @param[out] p_out Borrowed handle, NULL if the lookup fails.
    /// @param[in] p_lookup Returns a reference owned by the parent component.
    /// @return Status of the lookup.
    template <class T, class F> torchfea_status output_view(T **p_out, F p_lookup)
    {
        return output(p_out, [&] { return reinterpret_cast<T *>(&p_lookup()); });
    }

    /// @param[in] p_view Borrowed C view of a live native object.
    /// @return Native object with the caller's const qualification.
    template <class T, class Handle> T &borrow(Handle *p_view)
    {
        return required(reinterpret_cast<T *>(p_view));
    }

    /// Reads a specific definition or parameter type from an owning family handle.
    /// @tparam T Concrete record required by this C function.
    /// @tparam H Family handle retaining the record.
    /// @param[in] p_handle Live caller-owned handle.
    /// @return Record borrowed for the duration of the call.
    template <class T, class H> const T &read_record(const H *p_handle)
    {
        return dynamic_cast<const T &>(*required(p_handle).m_value);
    }

    /// Reads a specific constitutive law from a borrowed material view.
    /// @tparam T Concrete material required by this C function.
    /// @param[in] p_view Live material owned by an element or another material.
    /// @return Material borrowed for the duration of the call.
    template <class T> const T &material_view(const torchfea_handle_materials_base *p_view)
    {
        return dynamic_cast<const T &>(borrow<const torchfea::MaterialsBase>(p_view));
    }

    /// @param[in] p_name Required UTF-8 name or path.
    /// @return Checked nonempty string.
    const char *name(const char *p_name);

    /// @param[in] p_path Required UTF-8 path.
    /// @return Path in the platform's native encoding.
    std::filesystem::path path(const char *p_path);

    /// @param[in] p_names UTF-8 strings in registration or selection order.
    /// @param[in] p_count Number of names.
    /// @return Owned strings in input order.
    std::vector<std::string> names(const char *const *p_names, size_t p_count);

    /// @param[in] p_tensor Tensor handle provided by the caller.
    /// @return Tensor borrowed from a live handle.
    const torch::Tensor &tensor(const torchfea_handle_tensor *p_tensor);

    /// @param[in] p_value Tensor to publish.
    /// @return Owned handle for the C caller.
    torchfea_handle_tensor *owned(torch::Tensor p_value);

    /// @param[in] p_data Optional array of zero-based indices.
    /// @param[in] p_count Number of entries, zero for an empty array.
    /// @return Independent index vector.
    std::vector<int64_t> indices(const int64_t *p_data, size_t p_count);

    /// Reads floating-point deformation gradients for a solid or material query.
    /// @param[in] p_F Borrowed tensor with element and quadrature axes.
    /// @return Validated tensor on the caller's device.
    const torch::Tensor &deformation_gradients(const torchfea_handle_tensor *p_F);

    /// Checks the full displacement size before accessing a member's coordinates.
    /// @param[in] p_member Member receiving full assembly coordinates.
    /// @param[in] p_rgc Input tensor borrowed for this call.
    /// @param[in] p_evaluate Whether to require prepared integration data.
    /// @return Displacements on the component device.
    torch::Tensor displacements(const torchfea::AssemblyMember &p_member, const torchfea_handle_tensor *p_rgc,
                                const bool p_evaluate = true);

    /// @param[in] p_entries Named definitions or inputs in iteration order.
    /// @param[in] p_index Zero-based position.
    /// @return Name borrowed from the selected entry.
    template <class T> const char *entry_name(const T &p_entries, const size_t p_index)
    {
        if (p_index >= p_entries.size())
        {
            throw std::out_of_range("Name index out of range.");
        }
        return std::next(p_entries.begin(), p_index)->first.c_str();
    }

    /// Publishes related tensor handles together after all allocations succeed.
    /// @param[out] p_outputs Required distinct slots, set to NULL on failure.
    /// @param[in] p_read Returns the tensors in output order.
    /// @param[in] p_optional_last Allow an omitted tangent in the last slot.
    /// @return Status of the snapshot query.
    template <size_t N, class F>
    torchfea_status output_tensors(const std::array<torchfea_handle_tensor **, N> &p_outputs, F p_read,
                                   const bool p_optional_last = false)
    {
        return invoke_api(
            [&]
            {
                for (auto slot : p_outputs)
                {
                    if (slot)
                    {
                        *slot = nullptr;
                    }
                }
                for (size_t i = 0; i < N; ++i)
                {
                    const auto first = p_outputs.begin();
                    require(p_outputs[i] && std::find(first, first + i, p_outputs[i]) == first + i,
                            "Expected distinct tensor output slots.");
                }
                auto values = p_read();
                std::array<std::unique_ptr<torchfea_handle_tensor>, N> handles;
                for (size_t i = 0; i < N; ++i)
                {
                    if (p_optional_last && i + 1 == N && !values[i].defined())
                    {
                        continue;
                    }
                    handles[i].reset(owned(std::move(values[i])));
                }
                for (size_t i = 0; i < N; ++i)
                {
                    *p_outputs[i] = handles[i].release();
                }
            });
    }

} // namespace torchfea::detail
