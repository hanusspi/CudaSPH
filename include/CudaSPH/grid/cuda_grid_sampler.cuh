#pragma once

#include <CudaSPH/common/types.h>
#include <CudaSPH/grid/cuda_grid.h>

#ifdef __CUDACC__
#include <CudaSPH/kernels/shape_functions.cuh>
#endif

namespace cudasph {

#ifdef __CUDACC__
// Sample a field at a given position using cubic Lagrange interpolation
// Returns interpolated value, optionally computes gradient
// This is a device function for use in CUDA kernels
CUDA_DEVICE inline bool sampleField(
    const CudaGridParams& params,
    const CudaGridFieldDevice& field,
    const Vec3d& pos,
    double& value,
    Vec3d* gradient = nullptr)
{
    // Check if position is within domain
    if (pos.x < params.domain_min.x || pos.x > params.domain_max.x ||
        pos.y < params.domain_min.y || pos.y > params.domain_max.y ||
        pos.z < params.domain_min.z || pos.z > params.domain_max.z) {
        return false;
    }

    // Compute cell indices
    Vec3d local = (pos - params.domain_min) * params.inv_cell_size;
    int ix = static_cast<int>(local.x);
    int iy = static_cast<int>(local.y);
    int iz = static_cast<int>(local.z);

    // Clamp to valid range
    if (ix < 0) ix = 0;
    if (iy < 0) iy = 0;
    if (iz < 0) iz = 0;
    if (ix >= static_cast<int>(params.resolution[0])) ix = params.resolution[0] - 1;
    if (iy >= static_cast<int>(params.resolution[1])) iy = params.resolution[1] - 1;
    if (iz >= static_cast<int>(params.resolution[2])) iz = params.resolution[2] - 1;

    // Compute global cell index
    uint32_t global_cell_idx = ix + params.resolution[0] * (iy + params.resolution[1] * iz);

    // Look up active cell index
    uint32_t active_cell_idx = field.d_cell_map[global_cell_idx];
    if (active_cell_idx == INVALID_CELL) {
        return false;
    }

    // Get cell corner
    Vec3d c0 = getCellCorner(ix, iy, iz, params.domain_min, params.cell_size);

    // Compute reference coordinates
    Vec3d xi = worldToReference(pos, c0, params.cell_size);

    // Compute shape functions
    ShapeFunctionValues N;
    ShapeFunctionGradients dN_storage;
    ShapeFunctionGradients* dN = gradient ? &dN_storage : nullptr;
    computeShapeFunctions(xi, N, dN);

    // Get node indices for this cell
    const uint32_t* cell_nodes = &field.d_cells[active_cell_idx * 32];

    // Interpolate value
    value = 0.0;
    for (int i = 0; i < 32; ++i) {
        uint32_t node_idx = cell_nodes[i];
        value += N.N[i] * field.d_nodes[node_idx];
    }

    // Compute gradient if requested
    if (gradient) {
        // Scale factor for gradient (chain rule: d/dx = d/dxi * dxi/dx)
        // dxi/dx = 2 / cell_size
        Vec3d inv_h = Vec3d(2.0) / params.cell_size;

        gradient->x = 0.0;
        gradient->y = 0.0;
        gradient->z = 0.0;

        for (int i = 0; i < 32; ++i) {
            uint32_t node_idx = cell_nodes[i];
            double coeff = field.d_nodes[node_idx];
            gradient->x += dN_storage.dN[i][0] * coeff;
            gradient->y += dN_storage.dN[i][1] * coeff;
            gradient->z += dN_storage.dN[i][2] * coeff;
        }

        // Apply chain rule scaling
        gradient->x *= inv_h.x;
        gradient->y *= inv_h.y;
        gradient->z *= inv_h.z;
    }

    return true;
}

// CUDA kernel for batch interpolation
__global__ void interpolateKernel(
    CudaGridParams params,
    CudaGridFieldDevice field,
    const Vec3d* positions,
    double* values,
    Vec3d* gradients,  // Can be nullptr if gradients not needed
    bool* valid,
    size_t n_points);

// Host function to launch interpolation kernel
void launchInterpolation(
    const CudaGridDevice& grid,
    uint32_t field_id,
    const Vec3d* d_positions,
    double* d_values,
    Vec3d* d_gradients,  // Can be nullptr
    bool* d_valid,
    size_t n_points,
    cudaStream_t stream = 0);

#endif // __CUDACC__

} // namespace cudasph
