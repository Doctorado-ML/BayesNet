# Level 2 tests of the 2.0.0 development: heavy checks that need the datasets
# and the results of the BoostA2DE experiment. They are not part of the suite.
# See tests/level2/README.md and build.sh.
cmake_minimum_required(VERSION 3.27)
project(bayesnet_level2 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PLATFORM_SOURCE "" CACHE PATH "Sources of Platform (the folder that has src/common/Dataset.cpp)")
if(NOT EXISTS "${PLATFORM_SOURCE}/src/common/Dataset.cpp")
    message(FATAL_ERROR "PLATFORM_SOURCE must be the folder of the Platform sources")
endif()

find_package(arff-files CONFIG REQUIRED)
# The library, built here from the sources of this tree with its own options
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. bayesnet)

# SourceData.h is generated from its template, as the CMake of Platform does
set(TEST_DATA_PATH "tests/data")
configure_file(${PLATFORM_SOURCE}/src/common/SourceData.h.in ${CMAKE_BINARY_DIR}/platform_gen/SourceData.h @ONLY)

add_executable(protocol protocol.cc ${PLATFORM_SOURCE}/src/common/Dataset.cpp ${PLATFORM_SOURCE}/src/common/Discretization.cpp)
target_include_directories(protocol PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_BINARY_DIR}/configured_files/include ${PLATFORM_SOURCE}/src ${PLATFORM_SOURCE}/src/common ${CMAKE_BINARY_DIR}/platform_gen)
target_compile_options(protocol PRIVATE -w)
# The dependencies come with the library, which links them
target_link_libraries(protocol PRIVATE bayesnet)

# Test M (step 3.5): the memory estimate of the A2DE engine against the resident memory
add_executable(memory memory.cc)
target_include_directories(memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_BINARY_DIR}/configured_files/include)
target_link_libraries(memory PRIVATE bayesnet)
