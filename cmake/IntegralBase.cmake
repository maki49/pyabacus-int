# Keep this list in upstream source_base order for review during snapshot
# updates. The full ABACUS target also builds solver and output utilities.
add_subdirectory("${BASE_PATH}/module_container"
                 "${PROJECT_BINARY_DIR}/base/module_container")

add_library(
  base OBJECT
  ${BASE_PATH}/assoc_laguerre.cpp
  ${BASE_PATH}/atom_basis_view.cpp
  ${BASE_PATH}/module_external/blas_connector_base.cpp
  ${BASE_PATH}/module_external/blas_connector_vector.cpp
  ${BASE_PATH}/module_external/blas_connector_matrix.cpp
  ${BASE_PATH}/clebsch_gordan_coeff.cpp
  ${BASE_PATH}/complexarray.cpp
  ${BASE_PATH}/complexmatrix.cpp
  ${BASE_PATH}/basis_flattened_indexing.cpp
  ${BASE_PATH}/element_basis_index.cpp
  ${BASE_PATH}/inverse_matrix.cpp
  ${BASE_PATH}/gather_math_lib_info.cpp
  ${BASE_PATH}/global_file.cpp
  ${BASE_PATH}/global_function.cpp
  ${BASE_PATH}/glob_fn_ddotreal.cpp
  ${BASE_PATH}/global_variable.cpp
  ${BASE_PATH}/intarray.cpp
  ${BASE_PATH}/math_integral.cpp
  ${BASE_PATH}/math_lebedev_laikov.cpp
  ${BASE_PATH}/math_polyint.cpp
  ${BASE_PATH}/math_sphbes.cpp
  ${BASE_PATH}/math_erf_complex.cpp
  ${BASE_PATH}/math_ylmreal.cpp
  ${BASE_PATH}/math_bspline.cpp
  ${BASE_PATH}/math_chebyshev.cpp
  ${BASE_PATH}/mathzone_add1.cpp
  ${BASE_PATH}/matrix.cpp
  ${BASE_PATH}/matrix3.cpp
  ${BASE_PATH}/memory_budget.cpp
  ${BASE_PATH}/memory_recorder.cpp
  ${BASE_PATH}/mymath.cpp
  ${BASE_PATH}/output.cpp
  ${BASE_PATH}/para_gemm.cpp
  ${BASE_PATH}/realarray.cpp
  ${BASE_PATH}/sph_bessel_rec_d1.cpp
  ${BASE_PATH}/sph_bessel_rec_d2.cpp
  ${BASE_PATH}/timer.cpp
  ${BASE_PATH}/tool_check.cpp
  ${BASE_PATH}/tool_quit.cpp
  ${BASE_PATH}/tool_title.cpp
  ${BASE_PATH}/ylm.cpp
  ${BASE_PATH}/parallel_common.cpp
  ${BASE_PATH}/parallel_shared_memory.cpp
  ${BASE_PATH}/parallel_cell.cpp
  ${BASE_PATH}/parallel_global.cpp
  ${BASE_PATH}/parallel_comm.cpp
  ${BASE_PATH}/parallel_reduce.cpp
  ${BASE_PATH}/parallel_device.cpp
  ${BASE_PATH}/parallel_grid.cpp
  ${BASE_PATH}/sph_bessel_tf.cpp
  ${BASE_PATH}/cubic_spline.cpp
  ${BASE_PATH}/parallel_blkcyc.cpp)

target_link_libraries(base PUBLIC container)
