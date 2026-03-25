# Tests CMakeLists.txt

# Test executables
add_executable(test_shape_functions test_shape_functions.cu)
target_link_libraries(test_shape_functions PRIVATE CudaSPH_kernels)
set_target_properties(test_shape_functions PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_executable(test_grid_sampling test_grid_sampling.cu)
target_link_libraries(test_grid_sampling PRIVATE
    CudaSPH_config
    CudaSPH_grid
    CudaSPH_kernels
    Discregrid
)
set_target_properties(test_grid_sampling PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Register tests with CTest
add_test(NAME ShapeFunctions COMMAND test_shape_functions)
