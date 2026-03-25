#include <CudaSPH/grid/cuda_grid_sampler.cuh>
#include <cuda_runtime.h>

namespace cudasph {

__global__ void interpolateKernel(
    CudaGridParams params,
    CudaGridFieldDevice field,
    const Vec3f* positions,
    float* values,
    Vec3f* gradients,
    bool* valid,
    uint32_t n_points)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    Vec3f pos = positions[idx];
    float value = 0.0f;
    Vec3f grad;
    Vec3f* grad_ptr = gradients ? &grad : nullptr;

    bool is_valid = sampleField(params, field, pos, value, grad_ptr);

    values[idx] = value;
    if (valid) {
        valid[idx] = is_valid;
    }
    if (gradients) {
        gradients[idx] = grad;
    }
}

void launchInterpolation(
    const CudaGridDevice& grid,
    uint32_t field_id,
    const Vec3f* d_positions,
    float* d_values,
    Vec3f* d_gradients,
    bool* d_valid,
    uint32_t n_points,
    cudaStream_t stream)
{
    if (n_points == 0 || field_id >= grid.n_fields) return;

    const int block_size = 256;
    const int num_blocks = static_cast<int>((n_points + block_size - 1) / block_size);

    // Copy field struct to get device pointers
    CudaGridFieldDevice field = grid.fields[field_id];

    interpolateKernel<<<num_blocks, block_size, 0, stream>>>(
        grid.params,
        field,
        d_positions,
        d_values,
        d_gradients,
        d_valid,
        n_points
    );
}

} // namespace cudasph
