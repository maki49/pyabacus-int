# ModuleBase and ModuleNAO share the same native transform and math code.
pybind11_add_module(_base_pack MODULE py_base_math.cpp angular.cpp)
target_link_libraries(_base_pack PRIVATE naopack)
target_compile_definitions(_base_pack PRIVATE VERSION_INFO=${PROJECT_VERSION})

if(APPLE)
  set(loader_path "@loader_path")
else()
  set(loader_path "$ORIGIN")
endif()
set_target_properties(_base_pack PROPERTIES INSTALL_RPATH
                                            "${loader_path}/../ModuleNAO")
install(TARGETS _base_pack DESTINATION ${TARGET_PACK}/ModuleBase)
