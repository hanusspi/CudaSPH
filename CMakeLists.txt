cmake_minimum_required(VERSION 3.18)
project(CudaSPH LANGUAGES CXX CUDA)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architectures (RTX 20xx/30xx/40xx)
set(CMAKE_CUDA_ARCHITECTURES 75 86 89)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Download Eigen3 using FetchContent
include(FetchContent)
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
# Don't build Eigen tests
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(eigen)

# Download nlohmann/json for config parsing
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json)

# Set EIGEN3_INCLUDE_DIR for Discregrid
set(EIGEN3_INCLUDE_DIR "${eigen_SOURCE_DIR}" CACHE PATH "Eigen3 include directory" FORCE)

# Add Discregrid as subdirectory
set(BUILD_CMD_EXECUTABLE OFF CACHE BOOL "" FORCE)
add_subdirectory(Discregrid-master)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Library: CudaSPH_kernels (CUDA kernels, no Eigen dependency)
add_library(CudaSPH_kernels STATIC
    src/kernels/shape_functions.cu
)
target_include_directories(CudaSPH_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(CudaSPH_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# Library: CudaSPH_sph (SPH solver CUDA kernels)
add_library(CudaSPH_sph STATIC
    src/sph/cuda_kernels.cu
)
target_include_directories(CudaSPH_sph PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(CudaSPH_sph PUBLIC
    CUDA::cudart
)
set_target_properties(CudaSPH_sph PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# Library: CudaSPH_grid (grid handling, depends on Discregrid/Eigen)
add_library(CudaSPH_grid STATIC
    src/grid/grid_transfer.cpp
    src/grid/cuda_grid_sampler.cu
    # Include Discregrid's gauss quadrature for volume map generation
    Discregrid-master/cmd/generate_density_map/gauss_quadrature.cpp
)
target_include_directories(CudaSPH_grid PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(CudaSPH_grid PUBLIC
    ${EIGEN3_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/Discregrid-master/discregrid/include
    # Include path for SPH kernel and gauss quadrature headers
    ${CMAKE_CURRENT_SOURCE_DIR}/Discregrid-master/cmd/generate_density_map
)
target_link_libraries(CudaSPH_grid PUBLIC
    CudaSPH_kernels
    Discregrid
    CUDA::cudart
)
set_target_properties(CudaSPH_grid PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# Library: CudaSPH_io (VTK writer, no Eigen dependency)
add_library(CudaSPH_io STATIC
    src/io/vtk_writer.cpp
)
target_include_directories(CudaSPH_io PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(CudaSPH_io PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# Library: CudaSPH_config (JSON config + file dialog)
add_library(CudaSPH_config STATIC
    src/config/config.cpp
)
target_include_directories(CudaSPH_config PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(CudaSPH_config PUBLIC
    nlohmann_json::nlohmann_json
    CudaSPH_grid
)
if(WIN32)
    target_link_libraries(CudaSPH_config PRIVATE ole32 uuid)
endif()
set_target_properties(CudaSPH_config PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# Enable testing
enable_testing()

# Add subdirectories
add_subdirectory(tests)
add_subdirectory(apps)

# Print configuration summary
message(STATUS "")
message(STATUS "CudaSPH Configuration:")
message(STATUS "  CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "")
