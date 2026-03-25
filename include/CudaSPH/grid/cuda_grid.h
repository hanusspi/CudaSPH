#pragma once

#include <CudaSPH/common/types.h>
#include <cstddef>

namespace cudasph {

// GPU grid parameters (uses float for GPU efficiency)
struct CudaGridParams {
    Vec3f domain_min;
    Vec3f domain_max;
    uint32_t resolution[3];
    Vec3f cell_size;
    Vec3f inv_cell_size;
    uint32_t n_cells;
    uint32_t n_fields;
};

// GPU field data for a single discretization
struct CudaGridFieldDevice {
    float* d_nodes;            // Coefficient values at nodes (flat array)
    uint32_t* d_cells;         // 32 node indices per active cell (flat: n_active_cells * 32)
    uint32_t* d_cell_map;      // Global cell index -> active cell index (INVALID_CELL = inactive)
    uint32_t n_nodes;          // Total number of nodes for this field
    uint32_t n_active_cells;   // Number of active cells for this field
};

// Complete GPU grid with all fields
struct CudaGridDevice {
    CudaGridParams params;
    CudaGridFieldDevice* fields;   // Array of fields on device
    uint32_t n_fields;

    // Device pointers (managed by GridTransfer)
    CudaGridFieldDevice* d_fields; // Device copy of fields array
};

// Host-side representation (still double for accurate generation)
struct CudaGridFieldHost {
    const double* nodes;
    const uint32_t* cells;       // 32 node indices per active cell
    const uint32_t* cell_map;    // Global -> active cell mapping
    size_t n_nodes;
    size_t n_active_cells;
    size_t n_total_cells;
};

struct CudaGridHost {
    CudaGridParams params;
    CudaGridFieldHost* fields;
    size_t n_fields;
};

// Interpolation result structure (float for GPU)
struct InterpolationResult {
    float value;
    Vec3f gradient;
    bool valid;
};

} // namespace cudasph
