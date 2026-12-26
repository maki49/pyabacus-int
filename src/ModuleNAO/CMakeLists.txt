# add nao shared library
list(
  APPEND
  _naos
  two_center.cpp
  ${NAO_PATH}/atomic_radials.cpp
  ${NAO_PATH}/beta_radials.cpp
  ${NAO_PATH}/hydrogen_radials.cpp
  ${NAO_PATH}/numerical_radial.cpp
  ${NAO_PATH}/pswfc_radials.cpp
  ${NAO_PATH}/radial_collection.cpp
  ${NAO_PATH}/radial_set.cpp
  ${NAO_PATH}/real_gaunt_table.cpp
  ${NAO_PATH}/smoothgen.cpp
  ${NAO_PATH}/sphbes_radials.cpp
  ${NAO_PATH}/two_center_bundle.cpp
  ${NAO_PATH}/two_center_integrator.cpp
  ${NAO_PATH}/two_center_table.cpp
  ${BASE_PATH}/parallel_shared_memory.cpp
  # dependency
  ${ABACUS_SOURCE_DIR}/source_base/kernels/math_ylm_op.cpp
  ${ABACUS_SOURCE_DIR}/source_base/kernels/math_kernel_op.cpp
  ${ABACUS_SOURCE_DIR}/source_base/kernels/math_kernel_op_vec.cpp
  ${ABACUS_SOURCE_DIR}/source_base/module_device/memory_op.cpp
  ${ABACUS_SOURCE_DIR}/source_base/module_device/device.cpp
  ${ABACUS_SOURCE_DIR}/source_base/module_device/device_helpers.cpp)
add_library(naopack SHARED ${_naos})

# Only enable the window API. Orbital loading must remain rank-local.
if(PYABACUS_MPI OR PYABACUS_RI)
  target_compile_definitions(naopack PUBLIC ABACUS_MPI_SHARED_MEMORY)
  target_link_libraries(naopack MPI::MPI_CXX)
endif()

# link math_libs
if(MKL_FOUND)
  target_link_libraries(naopack MPI::MPI_CXX OpenMP::OpenMP_CXX)
endif()

target_link_libraries(naopack base parameter container orb ${math_libs})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(naopack PRIVATE "LINKER:-z,defs")
endif()

list(APPEND pymodule_nao ${PROJECT_SOURCE_DIR}/src/ModuleNAO/py_m_nao.cpp)

pybind11_add_module(_nao_pack MODULE ${pymodule_nao})
target_link_libraries(_nao_pack PRIVATE pybind11::headers naopack)
if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(_nao_pack PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_definitions(_nao_pack PRIVATE VERSION_INFO=${PROJECT_VERSION})

set_target_properties(naopack PROPERTIES INSTALL_RPATH "$ORIGIN")
set_target_properties(_nao_pack PROPERTIES INSTALL_RPATH "$ORIGIN")

install(TARGETS _nao_pack naopack DESTINATION ${TARGET_PACK}/ModuleNAO)
