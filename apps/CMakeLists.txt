# Applications CMakeLists.txt

add_executable(cudasph_sim main.cpp)
target_link_libraries(cudasph_sim PRIVATE
    CudaSPH_config
    CudaSPH_grid
    CudaSPH_kernels
    CudaSPH_sph
    CudaSPH_io
    Discregrid
)
