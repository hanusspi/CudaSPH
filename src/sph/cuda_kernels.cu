#include <CudaSPH/sph/cuda_kernels.cuh>
#include <cuda_runtime.h>

namespace cudasph {

__global__ void wcsphIntegrateKernel(
    Vec3f* positions,
    Vec3f* velocities,
    float* densities,
    float* pressures,
    uint32_t count,
    WCSPHParams params)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Load particle data
    Vec3f pos = positions[idx];
    Vec3f vel = velocities[idx];

    // Simple Euler integration with gravity
    vel += params.gravity * params.dt;
    pos += vel * params.dt;

    // Simple floor collision (ground at y=0)
    if (pos.y < params.particle_radius) {
        pos.y = params.particle_radius;
        vel.y *= -0.5f;  // Bounce with damping
    }

    // Store results
    positions[idx] = pos;
    velocities[idx] = vel;
}

void launchWCSPHKernel(
    ParticlesDevice& particles,
    const WCSPHParams& params,
    cudaStream_t stream)
{
    if (particles.count == 0) return;

    const int block_size = 256;
    const int num_blocks = (particles.count + block_size - 1) / block_size;

    wcsphIntegrateKernel<<<num_blocks, block_size, 0, stream>>>(
        particles.positions,
        particles.velocities,
        particles.densities,
        particles.pressures,
        particles.count,
        params
    );
}

} // namespace cudasph
