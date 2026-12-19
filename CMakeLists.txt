cmake_minimum_required(VERSION 3.27)

project(bayesnet
  VERSION 1.5.1
  DESCRIPTION "Bayesian Network and basic classifiers Library."
  HOMEPAGE_URL "https://github.com/rmontanana/bayesnet"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
cmake_policy(SET CMP0135 NEW)

# Global CMake variables
# ----------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED            ON)
set(CMAKE_CXX_EXTENSIONS                  OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS          ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")


if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    MESSAGE("Debug mode")
else(CMAKE_BUILD_TYPE STREQUAL "Debug")
    MESSAGE("Release mode")
endif (CMAKE_BUILD_TYPE STREQUAL "Debug")

# Options
# -------
option(ENABLE_TESTING "Unit testing build"                       OFF)
option(ENABLE_BENCHMARK "Build the performance profilers"        OFF)
option(ENABLE_COVERAGE "Instrument the tests for gcov/lcov"      OFF)
option(ENABLE_SANITIZERS "Build the tests with ASan and UBSan"   OFF)
option(ENABLE_TSAN       "Build the tests with ThreadSanitizer"  OFF)
    
find_package(Torch CONFIG REQUIRED)
if(NOT TARGET torch::torch)
    add_library(torch::torch INTERFACE IMPORTED GLOBAL)
    # expose include paths and libraries that the find-module discovered
    set_target_properties(torch::torch PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${TORCH_INCLUDE_DIRS}"
        INTERFACE_LINK_LIBRARIES      "${TORCH_LIBRARIES}")
endif()

find_package(fimdlp CONFIG REQUIRED)
find_package(folding CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)

add_subdirectory(config)

# Add the library
# ---------------
include_directories(
    ${bayesnet_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}/configured_files/include
)

file(GLOB_RECURSE Sources "bayesnet/*.cc")

add_library(bayesnet ${Sources})

target_link_libraries(bayesnet
    nlohmann_json::nlohmann_json
    folding::folding
    fimdlp::fimdlp
    torch::torch
    arff-files::arff-files
)



# Testing
# -------
if (ENABLE_TESTING)
    MESSAGE(STATUS "Testing enabled")
    # Coverage instrumentation is opt-in because it is expensive to run, not just to
    # build: with GCC it makes the suite 16x slower (31s -> 508s on an x86_64 Debug
    # build), which is the difference between a test loop you run on every edit and
    # one you avoid. Clang's is far cheaper, which is why this only became obvious
    # when the same suite took 2 minutes on macOS. `make test` builds without it and
    # `make coverage` builds with it, in its own directory so neither forces the
    # other to recompile. The two accompanying flags exist to serve gcov as well --
    # they keep constructors and member functions from being elided or inlined so
    # that lines are attributed to the right place -- so they are opt-in too.
    if (ENABLE_COVERAGE)
        MESSAGE(STATUS "Coverage instrumentation enabled")
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fprofile-arcs -ftest-coverage -fno-elide-constructors")
        if (NOT ${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
            set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fno-default-inline")
        endif()
        # With GCC every out-of-line copy of a libstdc++ or libtorch helper
        # (string::size, map lookups, tensor plumbing) gets its own global
        # counters, and the prediction thread pool (one thread per core) hammers
        # them all at once: the cache-line contention made BoostAODE 20x slower
        # than uninstrumented on a 32-thread box. Only our own code is reported,
        # so only our own code is instrumented.
        if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fprofile-filter-files=${CMAKE_SOURCE_DIR}/bayesnet/")
        endif()
    endif (ENABLE_COVERAGE)
    # AddressSanitizer and UndefinedBehaviorSanitizer, in a build of their own
    # (`make test-asan`). Only the code compiled here is instrumented: libtorch
    # and the other dependencies are the binaries of the Conan cache.
    if (ENABLE_SANITIZERS)
        MESSAGE(STATUS "Sanitizers enabled (address, undefined)")
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined")
        add_link_options(-fsanitize=address,undefined)
    endif (ENABLE_SANITIZERS)
    # ThreadSanitizer, in another build (`make test-tsan`): it cannot be
    # combined with AddressSanitizer. As above, only the code compiled here is
    # instrumented.
    if (ENABLE_TSAN)
        if (ENABLE_SANITIZERS)
            message(FATAL_ERROR "ENABLE_TSAN and ENABLE_SANITIZERS cannot be used together")
        endif()
        MESSAGE(STATUS "Sanitizers enabled (thread)")
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fsanitize=thread -fno-omit-frame-pointer")
        add_link_options(-fsanitize=thread)
    endif (ENABLE_TSAN)
    find_package(Catch2 CONFIG REQUIRED)
    find_package(arff-files CONFIG REQUIRED)
    enable_testing()
    include(CTest)
    add_subdirectory(tests)
endif (ENABLE_TESTING)

# Benchmarks
# ----------
if (ENABLE_BENCHMARK)
    MESSAGE(STATUS "Benchmarks enabled")
    add_subdirectory(benchmark/xba2de_profile)
endif (ENABLE_BENCHMARK)

# Installation
# ------------
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/bayesnetConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/bayesnetConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/bayesnetConfig.cmake"
    INSTALL_DESTINATION share/bayesnet)

install(TARGETS bayesnet
        EXPORT bayesnetTargets
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib)

install(DIRECTORY bayesnet/
    DESTINATION include/bayesnet
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.hpp")
install(FILES ${CMAKE_BINARY_DIR}/configured_files/include/bayesnet/config.h 
    DESTINATION include/bayesnet)

install(EXPORT bayesnetTargets
        FILE bayesnetTargets.cmake
        NAMESPACE bayesnet::
        DESTINATION share/bayesnet)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/bayesnetConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/bayesnetConfigVersion.cmake"
    DESTINATION share/bayesnet
)
# Documentation
# -------------
find_package(Doxygen)
if (Doxygen_FOUND)
  set(DOC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/docs)
  set(doxyfile_in ${DOC_DIR}/Doxyfile.in)
  set(doxyfile ${DOC_DIR}/Doxyfile)
  configure_file(${doxyfile_in} ${doxyfile} @ONLY)
  doxygen_add_docs(doxygen
      WORKING_DIRECTORY ${DOC_DIR}
    CONFIG_FILE ${doxyfile})
else (Doxygen_FOUND) 
  MESSAGE("* Doxygen not found")
endif (Doxygen_FOUND)
