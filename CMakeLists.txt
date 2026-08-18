cmake_minimum_required(VERSION 3.16)
project(FreeEnergyTransformers LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")

find_package(OpenMP)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(FET_CORE_SOURCES
    src/tensor.cpp
    src/lateral_coupling.cpp
    src/fe_dynamics.cpp
    src/fe_layer.cpp
    src/layers.cpp
    src/fe_transformer.cpp
    src/tokenizer.cpp
    src/dataset.cpp
)

add_library(fet_core STATIC ${FET_CORE_SOURCES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fet_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(fet src/main.cpp)
target_link_libraries(fet PRIVATE fet_core)

enable_testing()
add_executable(test_fet tests/test_fet.cpp)
target_link_libraries(test_fet PRIVATE fet_core)
add_test(NAME FetUnitTests COMMAND test_fet)

