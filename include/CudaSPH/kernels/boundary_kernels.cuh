#pragma once

#include <CudaSPH/common/types.h>
#include <CudaSPH/grid/cuda_grid.h>
#include <CudaSPH/grid/cuda_grid_sampler.cuh>
#include <CudaSPH/kernels/sph_kernels.cuh>

namespace cudasph {

// Field indices convention (matches Discregrid output)
constexpr uint32_t FIELD_SDF = 0;      // Signed distance field
constexpr uint32_t FIELD_DENSITY = 1;  // Boundary density map (for pressure correction)
constexpr uint32_t FIELD_VOLUME = 2;   // Volume map (if generated)

// ============================================================================
// Example: Query SDF and compute boundary force
// ============================================================================

// Device function to compute boundary force using SDF gradient
// Returns force vector pushing particle away from boundary
CUDA_DEVICE inline Vec3d computeBoundaryForceSDF(
    const CudaGridParams& params,
    const CudaGridFieldDevice& sdf_field,
    const Vec3d& pos,
    double particle_radius,
    double stiffness = 10000.0)
{
    double sdf_value;
    Vec3d sdf_gradient;

    // Sample SDF with gradient
    bool valid = sampleField(params, sdf_field, pos, sdf_value, &sdf_gradient);

    if (!valid) {
        return Vec3d(0.0);
    }

    // Penetration depth (negative SDF means inside boundary)
    double penetration = particle_radius - sdf_value;

    if (penetration > 0.0) {
        // Normalize gradient (points outward from surface)
        double grad_len = sdf_gradient.length();
        if (grad_len > 1e-10) {
            Vec3d normal = sdf_gradient / grad_len;
            // Push particle out with spring force
            return normal * (stiffness * penetration);
        }
    }

    return Vec3d(0.0);
}

// ============================================================================
// Example: Query density map for WCSPH boundary handling
// ============================================================================

// Device function to get boundary contribution to density
// This is used in WCSPH to correct density near boundaries
CUDA_DEVICE inline double getBoundaryDensityContribution(
    const CudaGridParams& params,
    const CudaGridFieldDevice& density_field,
    const Vec3d& pos,
    double rest_density)
{
    double density_value;

    // Sample density map (no gradient needed for density correction)
    bool valid = sampleField(params, density_field, pos, density_value, nullptr);

    if (!valid) {
        return 0.0;
    }

    // The density map stores: sum of W(r) for boundary particles
    // Multiply by rest_density to get actual density contribution
    return density_value * rest_density;
}

// ============================================================================
// Example: Combined boundary handling kernel
// ============================================================================

// CUDA kernel demonstrating full boundary handling
__global__ void applyBoundaryConditionsKernel(
    CudaGridParams params,
    CudaGridFieldDevice sdf_field,
    CudaGridFieldDevice density_field,
    Vec3d* positions,
    Vec3d* velocities,
    double* densities,
    Vec3d* forces,
    size_t n_particles,
    double particle_radius,
    double rest_density,
    double boundary_stiffness,
    double damping)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    Vec3d pos = positions[idx];
    Vec3d vel = velocities[idx];

    // --- 1. Query SDF for collision detection ---
    double sdf_value;
    Vec3d sdf_gradient;
    bool in_domain = sampleField(params, sdf_field, pos, sdf_value, &sdf_gradient);

    if (in_domain) {
        // Check if particle penetrates boundary
        double penetration = particle_radius - sdf_value;

        if (penetration > 0.0) {
            double grad_len = sdf_gradient.length();
            if (grad_len > 1e-10) {
                Vec3d normal = sdf_gradient / grad_len;

                // Apply penalty force
                forces[idx] += normal * (boundary_stiffness * penetration);

                // Apply velocity damping in normal direction
                double vn = vel.dot(normal);
                if (vn < 0.0) {
                    // Moving into boundary - apply damping
                    velocities[idx] -= normal * (vn * damping);
                }
            }
        }

        // --- 2. Query density map for pressure correction ---
        double boundary_density;
        if (sampleField(params, density_field, pos, boundary_density, nullptr)) {
            // Add boundary contribution to particle density
            densities[idx] += boundary_density * rest_density;
        }
    }
}

// Host function to launch boundary kernel
inline void launchBoundaryConditions(
    const CudaGridDevice& grid,
    Vec3d* d_positions,
    Vec3d* d_velocities,
    double* d_densities,
    Vec3d* d_forces,
    size_t n_particles,
    double particle_radius,
    double rest_density,
    double boundary_stiffness,
    double damping,
    cudaStream_t stream = 0)
{
    if (n_particles == 0 || grid.n_fields < 2) return;

    const int block_size = 256;
    const int num_blocks = static_cast<int>((n_particles + block_size - 1) / block_size);

    // Get SDF (field 0) and density map (field 1)
    CudaGridFieldDevice sdf_field = grid.fields[FIELD_SDF];
    CudaGridFieldDevice density_field = grid.fields[FIELD_DENSITY];

    applyBoundaryConditionsKernel<<<num_blocks, block_size, 0, stream>>>(
        grid.params,
        sdf_field,
        density_field,
        d_positions,
        d_velocities,
        d_densities,
        d_forces,
        n_particles,
        particle_radius,
        rest_density,
        boundary_stiffness,
        damping
    );
}

// ============================================================================
// Example: Simple SDF-only boundary (for testing)
// ============================================================================

__global__ void simpleBoundaryKernel(
    CudaGridParams params,
    CudaGridFieldDevice sdf_field,
    Vec3d* positions,
    Vec3d* velocities,
    size_t n_particles,
    double particle_radius)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    Vec3d pos = positions[idx];

    // Query SDF
    double sdf;
    Vec3d grad;
    if (!sampleField(params, sdf_field, pos, sdf, &grad)) {
        return; // Outside domain
    }

    // If inside boundary (sdf < particle_radius), push out
    if (sdf < particle_radius) {
        double grad_len = grad.length();
        if (grad_len > 1e-10) {
            Vec3d normal = grad / grad_len;
            double correction = particle_radius - sdf;

            // Move particle to surface
            positions[idx] += normal * correction;

            // Reflect velocity
            double vn = velocities[idx].dot(normal);
            if (vn < 0.0) {
                velocities[idx] -= normal * (2.0 * vn * 0.8); // 0.8 = restitution
            }
        }
    }
}

} // namespace cudasph
