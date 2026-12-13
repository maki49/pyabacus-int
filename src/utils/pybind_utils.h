/** @brief NumPy validation, data access and copying for the integral bindings. */

#ifndef PYABACUS_UTILS_PYBIND_UTILS_H
#define PYABACUS_UTILS_PYBIND_UTILS_H

#include <cstddef>
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace pyabacus
{
namespace utils
{

/**
 * @brief Check that a numpy array is 1-dimensional
 * @param arr The numpy array to check
 * @param name Name of the array for error messages
 * @throws std::runtime_error if array is not 1D
 */
template <typename T>
void check_1d_array(const py::array_t<T>& arr, const std::string& name = "array")
{
    py::buffer_info info = arr.request();
    if (info.ndim != 1)
    {
        throw std::runtime_error(name + " must be 1-dimensional, got " + std::to_string(info.ndim) + " dimensions");
    }
}

/**
 * @brief Check that a numpy array has the expected size
 * @param arr The numpy array to check
 * @param expected_size Expected total number of elements
 * @param name Name of the array for error messages
 * @throws std::runtime_error if size doesn't match
 */
template <typename T>
void check_array_size(const py::array_t<T>& arr, std::size_t expected_size, const std::string& name = "array")
{
    if (static_cast<std::size_t>(arr.size()) != expected_size)
    {
        throw std::runtime_error(name + " must have size " + std::to_string(expected_size) + ", got "
                                 + std::to_string(arr.size()));
    }
}

/**
 * @brief Get mutable pointer to array data
 * @param arr The numpy array
 * @return Pointer to the array data
 */
template <typename T>
T* get_array_ptr(py::array_t<T>& arr)
{
    py::buffer_info info = arr.request();
    return static_cast<T*>(info.ptr);
}

/**
 * @brief Get const pointer to array data
 * @param arr The numpy array
 * @return Const pointer to the array data
 */
template <typename T>
const T* get_array_ptr(const py::array_t<T>& arr)
{
    py::buffer_info info = arr.request();
    return static_cast<const T*>(info.ptr);
}

/**
 * @brief Create 1D numpy array from raw pointer (copy)
 * @param ptr Source pointer
 * @param size Number of elements
 * @return New numpy array with copied data
 */
template <typename T>
py::array_t<T> numpy_from_ptr_copy(const T* ptr, std::size_t size)
{
    py::array_t<T> result(size);
    std::memcpy(result.mutable_data(), ptr, size * sizeof(T));
    return result;
}

} // namespace utils
} // namespace pyabacus

#endif // PYABACUS_UTILS_PYBIND_UTILS_H
