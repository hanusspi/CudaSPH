#pragma once
#include <CudaSPH/common/types.h>
#include <cuda_runtime.h>

namespace cudasph {

// Device-side particle data (Structure of Arrays for coalesced access)
struct ParticlesDevice {
    Vec3f* positions;
    Vec3f* velocities;
    float* densities;
    float* pressures;
    uint32_t count;
};

// WCSPH simulation parameters
struct WCSPHParams {
    float dt;
    float particle_radius;
    Vec3f gravity;
};

// Launch the WCSPH integration kernel
void launchWCSPHKernel(
    ParticlesDevice& particles,
    const WCSPHParams& params,
    cudaStream_t stream = 0
);

} // namespace cudasph
