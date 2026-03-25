#include <CudaSPH/grid/cuda_grid_sampler.cuh>
#include <cuda_runtime.h>

namespace cudasph {

__global__ void interpolateKernel(
    CudaGridParams params,
    CudaGridFieldDevice field,
    const Vec3d* positions,
    double* values,
    Vec3d* gradients,
    bool* valid,
    size_t n_points)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    Vec3d pos = positions[idx];
    double value = 0.0;
    Vec3d grad;
    Vec3d* grad_ptr = gradients ? &grad : nullptr;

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
    const Vec3d* d_positions,
    double* d_values,
    Vec3d* d_gradients,
    bool* d_valid,
    size_t n_points,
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
