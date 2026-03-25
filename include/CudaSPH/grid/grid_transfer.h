#pragma once

#include <CudaSPH/grid/cuda_grid.h>
#include <string>
#include <memory>
#include <vector>
#include <array>

// Forward declarations for Discregrid types (avoids Eigen in header)
namespace Discregrid {
    class CubicLagrangeDiscreteGrid;
}

namespace cudasph {

// GridTransfer: Bridge between Discregrid (CPU/Eigen) and CUDA types
// This is the ONLY file that uses Eigen (via Discregrid)
class GridTransfer {
public:
    GridTransfer();
    ~GridTransfer();

    // Load a Discregrid CDF file and prepare for GPU upload
    // Also accepts .obj files - will auto-generate SDF with default resolution
    bool loadFromFile(const std::string& filename);

    // Load from OBJ file with explicit SDF generation settings
    // resolution: grid resolution in each dimension
    // invert: whether to invert the SDF (inside becomes outside)
    // smoothing_length: SPH kernel support radius for volume map (0 = no volume map)
    // rest_density: rest density for volume map computation
    bool loadFromOBJ(const std::string& obj_path,
                     const std::array<unsigned int, 3>& resolution = {50, 50, 50},
                     bool invert = false,
                     double smoothing_length = 0.0,
                     double rest_density = 1000.0);

    // Load from an existing Discregrid grid (takes ownership)
    bool loadFromGrid(std::unique_ptr<Discregrid::CubicLagrangeDiscreteGrid> grid);

    // Upload to GPU, returns device grid
    // Caller should call freeDevice() when done
    bool uploadToDevice(CudaGridDevice& device_grid);

    // Free GPU memory
    void freeDevice(CudaGridDevice& device_grid);

    // Get grid parameters (available after load)
    const CudaGridParams& getParams() const { return m_params; }

    // Get number of fields
    size_t numFields() const { return m_params.n_fields; }

    // CPU interpolation (for testing)
    // Uses Discregrid directly
    bool interpolateCPU(uint32_t field_id, const Vec3d& pos, double& value, Vec3d* gradient = nullptr) const;

    // Get the underlying Discregrid object (for advanced use)
    Discregrid::CubicLagrangeDiscreteGrid* getDiscregrid() { return m_grid.get(); }
    const Discregrid::CubicLagrangeDiscreteGrid* getDiscregrid() const { return m_grid.get(); }

private:
    // Prepare host-side data from Discregrid
    bool prepareHostData();

    std::unique_ptr<Discregrid::CubicLagrangeDiscreteGrid> m_grid;
    CudaGridParams m_params;

    // Host-side data prepared for upload
    std::vector<CudaGridFieldHost> m_host_fields;
    std::vector<std::vector<double>> m_nodes_storage;
    std::vector<std::vector<uint32_t>> m_cells_storage;
    std::vector<std::vector<uint32_t>> m_cell_map_storage;

    bool m_loaded;
};

} // namespace cudasph
