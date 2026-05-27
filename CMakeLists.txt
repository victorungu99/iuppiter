cmake_minimum_required(VERSION 3.17)

project(IUPPITER LANGUAGES C CXX)

# =============================================================================
# Options
# =============================================================================

# Mutually exclusive hardware acceleration backends
option(USE_CPU "Enable CPU backend" OFF)
option(USE_REFERENCE "Enable Reference backend" OFF)
option(USE_OPENCL "Enable OpenCL backend" OFF)
option(USE_CUDA "Enable CUDA backend" OFF)

if(USE_CUDA)
  enable_language(CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "CUDA enabled but CMAKE_CUDA_ARCHITECTURES not set")
  endif()
endif()

# =============================================================================
# Project metadata
# =============================================================================

set(IUPPITER_MAJOR_VERSION 1)
set(IUPPITER_MINOR_VERSION 0)
set(IUPPITER_PATCH_VERSION 0)
set(IUPPITER_LIB_NAME "iuppiter_bindings")

# =============================================================================
# Compile commands symlink
# =============================================================================

if(CMAKE_EXPORT_COMPILE_COMMANDS)
  add_custom_target(
    update_compile_commands_symlink ALL
    COMMAND ${CMAKE_COMMAND} -E create_symlink ${CMAKE_BINARY_DIR}
            ${CMAKE_SOURCE_DIR}/build/latest
    COMMENT "Updating `latest` symlink to ${CMAKE_BINARY_DIR}")
endif()

# =============================================================================
# Dependencies
# =============================================================================

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(
  Python3
  COMPONENTS Interpreter Development
  REQUIRED)

include(${CMAKE_SOURCE_DIR}/cmake_modules/OpenMM.cmake)

# =============================================================================
# Source files
# =============================================================================

file(GLOB IUPPITER_C_SOURCE_FILES ${CMAKE_SOURCE_DIR}/format/src/*.c)

file(GLOB IUPPITER_CXX_SOURCE_FILES ${CMAKE_SOURCE_DIR}/src/*.cpp
     ${CMAKE_SOURCE_DIR}/format/src/*.cpp)

file(GLOB IUPPITER_SOURCE_INCLUDE_FILES ${CMAKE_SOURCE_DIR}/include/*.h*
     ${CMAKE_SOURCE_DIR}/format/inc/*.h*
     ${CMAKE_SOURCE_DIR}/format/inc/mdtraj/*.h*)

# =============================================================================
# Build types
# =============================================================================

set(CMAKE_CONFIGURATION_TYPES
    Debug Release RelWithDebInfo PGO_Train PGO_Use
    CACHE STRING "" FORCE)

if(NOT CMAKE_CONFIGURATION_TYPES)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release
                                               RelWithDebInfo PGO_Train PGO_Use)
endif()

# =============================================================================
# Profile-Guided Optimization (PGO) flags
# =============================================================================

set(PGO_DATA_ROOT "${CMAKE_SOURCE_DIR}/profile-data")
file(MAKE_DIRECTORY ${PGO_DATA_ROOT})

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(PGO_TRAIN_FLAGS
      -fprofile-generate=${PGO_DATA_ROOT}
      -fprofile-prefix-path=${CMAKE_BINARY_DIR} -fprofile-update=atomic
      -fno-reorder-blocks-and-partition)
  set(PGO_USE_FLAGS
      -fprofile-use=${PGO_DATA_ROOT} -fprofile-prefix-path=${CMAKE_BINARY_DIR}
      -fprofile-correction -fprofile-partial-training
      -fno-reorder-blocks-and-partition -fno-profile-reorder-functions)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(PGO_TRAIN_FLAGS -fprofile-instr-generate=${PGO_DATA_ROOT}/code.profraw)
  set(PGO_USE_FLAGS -fprofile-instr-use=${PGO_DATA_ROOT}/code.profdata)
endif()

# Disable pybind11's automatic strip post-build command (interferes with PGO)
set(CMAKE_STRIP
    ""
    CACHE FILEPATH "Strip disabled for PGO" FORCE)

# =============================================================================
# IPO / LTO check
# =============================================================================

include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT REASON)

if(NOT IPO_SUPPORTED)
  message(
    FATAL_ERROR
      "\n"
      "------------------------------------------------------------------\n"
      "FATAL: IPO/LTO is required but not supported.\n"
      "Reason: ${REASON}\n"
      "Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\n"
      "Path:     ${CMAKE_CXX_COMPILER}\n"
      "Linker:   ${CMAKE_LINKER}\n"
      "------------------------------------------------------------------\n"
      "Common fixes:\n"
      "  1. Use a modern linker: lld or gold.\n"
      "  2. If using LLVM from Conda: -DCMAKE_LINKER=llvm-ld\n"
      "  3. Ensure llvm-ar and llvm-ranlib are in PATH.\n")
endif()

# =============================================================================
# Shared compile/link options - defined once, reused by all targets
# =============================================================================

# Common compile options (applied to iuppiter_objects, propagated to consumers)
set(IUPPITER_COMPILE_OPTIONS
    -march=native
    -mtune=native
    -Wno-deprecated-declarations # OpenMM double4 / double4_16a / double4_32a
    $<$<CONFIG:Debug>:
    -fno-omit-frame-pointer
    -O0
    -g>
    $<$<CONFIG:Release>:
    -O3>
    $<$<CONFIG:RelWithDebInfo>:
    -O3
    -g
    -fno-omit-frame-pointer
    --coverage>
    $<$<CONFIG:PGO_Train>:
    -O3
    -g
    -fno-omit-frame-pointer
    ${PGO_TRAIN_FLAGS}>
    $<$<CONFIG:PGO_Use>:
    -O3
    -g
    ${PGO_USE_FLAGS}>)

# Common link options (applied to final link targets: .so and test executables)
set(IUPPITER_LINK_OPTIONS
    $<$<CONFIG:RelWithDebInfo>:--coverage>
    $<$<CONFIG:PGO_Train>:-fprofile-generate=${PGO_DATA_ROOT}>
    $<$<CONFIG:PGO_Use>: -fprofile-use=${PGO_DATA_ROOT} -Wl,--emit-relocs>)

# =============================================================================
# Object library - compiled ONCE, linked into all consumers
#
# This is the key to fast incremental builds with many test targets: - N test
# executables x M source files = M compilations total (not NxM) - Each test only
# compiles its own Test*.cpp; everything else is reused
# =============================================================================

# All sources except the pybind11 entry point (not needed by test executables)
set(IUPPITER_CXX_NO_BINDINGS ${IUPPITER_CXX_SOURCE_FILES})
list(REMOVE_ITEM IUPPITER_CXX_NO_BINDINGS ${CMAKE_SOURCE_DIR}/src/PyBind11.cpp)

add_library(
  iuppiter_objects OBJECT
  ${OPENMM_SOURCE_C_FILES}
  ${OPENMM_SOURCE_CXX_FILES}
  ${IUPPITER_C_SOURCE_FILES}
  ${IUPPITER_CXX_NO_BINDINGS}
  # Headers listed for IDE indexing; they are not compiled
  ${OPENMM_SOURCE_INCLUDE_FILES}
  ${IUPPITER_SOURCE_INCLUDE_FILES})

target_include_directories(
  iuppiter_objects
  PUBLIC $ENV{CONDA_PREFIX}/targets/x86_64-linux/include
         ${OPENMM_INCLUDE_DIRS}
         ${CMAKE_SOURCE_DIR}/include
         ${CMAKE_SOURCE_DIR}/format/inc
         ${CMAKE_SOURCE_DIR}/format/inc/mdtraj
         ${CMAKE_SOURCE_DIR}/pcg-cpp/include
         ${CMAKE_SOURCE_DIR}/pybind11/include)

# NOTE: MODULE_NAME is intentionally NOT set here. It is consumer-specific (the
# .so name and each test name differ), so each consuming target sets its own
# MODULE_NAME.
foreach(backend CPU REFERENCE OPENCL CUDA)
  if(USE_${backend})
    target_compile_definitions(iuppiter_objects PUBLIC USE_${backend}=1)
  else()
    target_compile_definitions(iuppiter_objects PUBLIC USE_${backend}=0)
  endif()
endforeach()

target_compile_options(iuppiter_objects PRIVATE ${IUPPITER_COMPILE_OPTIONS})

set_target_properties(
  iuppiter_objects
  PROPERTIES POSITION_INDEPENDENT_CODE ON # Required: objects are shared between
                                          # .so and executables
             CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS OFF
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON)

# =============================================================================
# Python module (pybind11)
# =============================================================================

add_subdirectory(pybind11)

pybind11_add_module(
  ${IUPPITER_LIB_NAME}
  ${CMAKE_SOURCE_DIR}/src/PyBind11.cpp # the only file NOT in iuppiter_objects
  $<TARGET_OBJECTS:iuppiter_objects>)

target_include_directories(
  ${IUPPITER_LIB_NAME}
  PRIVATE $<TARGET_PROPERTY:iuppiter_objects,INCLUDE_DIRECTORIES>)

target_compile_definitions(
  ${IUPPITER_LIB_NAME}
  PRIVATE MODULE_NAME=${IUPPITER_LIB_NAME}
          $<TARGET_PROPERTY:iuppiter_objects,COMPILE_DEFINITIONS>)

# Remove the -s flag that pybind11_add_module injects (interferes with PGO/BOLT)
get_target_property(_link_opts ${IUPPITER_LIB_NAME} LINK_OPTIONS)
if(_link_opts)
  list(REMOVE_ITEM _link_opts "-s")
  set_target_properties(${IUPPITER_LIB_NAME} PROPERTIES LINK_OPTIONS
                                                        "${_link_opts}")
endif()

target_link_options(${IUPPITER_LIB_NAME} PRIVATE ${IUPPITER_LINK_OPTIONS})

target_link_libraries(
  ${IUPPITER_LIB_NAME} PRIVATE BLAS::BLAS LAPACK::LAPACK OpenMP::OpenMP_CXX
                               Threads::Threads)

if(USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(${IUPPITER_LIB_NAME} PRIVATE CUDA::cuda_driver
                                                     CUDA::cufft CUDA::nvrtc)
elseif(USE_OPENCL)
  find_package(OpenCL REQUIRED)
  target_link_libraries(${IUPPITER_LIB_NAME} PRIVATE OpenCL::OpenCL)
endif()

if(USE_CUDA OR USE_OPENCL)
  add_dependencies(${IUPPITER_LIB_NAME} ${OPENMM_DEPENDENCIES})
endif()

set_target_properties(
  ${IUPPITER_LIB_NAME}
  PROPERTIES POSITION_INDEPENDENT_CODE ON
             CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS OFF
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON)

# IPO: enabled for Release / RelWithDebInfo / PGO_Use; NOT for PGO_Train
# (training binaries should not have cross-TU transformations that alter the
# call graph before profiling)
set_property(TARGET ${IUPPITER_LIB_NAME}
             PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
set_property(TARGET ${IUPPITER_LIB_NAME}
             PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE)
set_property(TARGET ${IUPPITER_LIB_NAME}
             PROPERTY INTERPROCEDURAL_OPTIMIZATION_PGO_Use TRUE)

# =============================================================================
# Python stubs
# =============================================================================

add_custom_command(
  TARGET ${IUPPITER_LIB_NAME}
  POST_BUILD
  COMMAND PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR} pybind11-stubgen
          ${IUPPITER_LIB_NAME} --output-dir ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Generating Python stubs for ${IUPPITER_LIB_NAME}")

# =============================================================================
# Install
# =============================================================================

install(TARGETS ${IUPPITER_LIB_NAME}
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX})

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${IUPPITER_LIB_NAME}.pyi"
        DESTINATION ${CMAKE_INSTALL_PREFIX})
