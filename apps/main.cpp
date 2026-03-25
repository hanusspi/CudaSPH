#include <CudaSPH/common/types.h>
#include <CudaSPH/config/config.h>
#include <CudaSPH/grid/grid_transfer.h>
#include <CudaSPH/grid/cuda_grid.h>
#include <CudaSPH/io/vtk_writer.h>
#include <CudaSPH/sph/cuda_kernels.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>

using namespace cudasph;

// Particle data with host and device storage
struct Particles {
    // Host data
    std::vector<Vec3f> positions;
    std::vector<Vec3f> velocities;
    std::vector<float> densities;
    std::vector<float> pressures;

    // Device data
    ParticlesDevice d_particles = {};

    size_t size() const { return positions.size(); }

    void resize(size_t n) {
        positions.resize(n);
        velocities.resize(n);
        densities.resize(n);
        pressures.resize(n);
    }

    void allocateDevice() {
        size_t n = size();
        cudaMalloc(&d_particles.positions, n * sizeof(Vec3f));
        cudaMalloc(&d_particles.velocities, n * sizeof(Vec3f));
        cudaMalloc(&d_particles.densities, n * sizeof(float));
        cudaMalloc(&d_particles.pressures, n * sizeof(float));
        d_particles.count = static_cast<uint32_t>(n);
    }

    void uploadToDevice() {
        size_t n = size();
        cudaMemcpy(d_particles.positions, positions.data(), n * sizeof(Vec3f), cudaMemcpyHostToDevice);
        cudaMemcpy(d_particles.velocities, velocities.data(), n * sizeof(Vec3f), cudaMemcpyHostToDevice);
        cudaMemcpy(d_particles.densities, densities.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_particles.pressures, pressures.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    }

    void downloadFromDevice() {
        size_t n = size();
        cudaMemcpy(positions.data(), d_particles.positions, n * sizeof(Vec3f), cudaMemcpyDeviceToHost);
        cudaMemcpy(velocities.data(), d_particles.velocities, n * sizeof(Vec3f), cudaMemcpyDeviceToHost);
        cudaMemcpy(densities.data(), d_particles.densities, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(pressures.data(), d_particles.pressures, n * sizeof(float), cudaMemcpyDeviceToHost);
    }

    void freeDevice() {
        cudaFree(d_particles.positions);
        cudaFree(d_particles.velocities);
        cudaFree(d_particles.densities);
        cudaFree(d_particles.pressures);
        d_particles = {};
    }
};

// Initialize particles in a block
void initializeParticles(Particles& particles, const Vec3d& min_corner, const Vec3d& max_corner, double spacing)
{
    std::vector<Vec3f> positions;

    for (double x = min_corner.x; x <= max_corner.x; x += spacing) {
        for (double y = min_corner.y; y <= max_corner.y; y += spacing) {
            for (double z = min_corner.z; z <= max_corner.z; z += spacing) {
                positions.push_back(Vec3f(
                    static_cast<float>(x),
                    static_cast<float>(y),
                    static_cast<float>(z)));
            }
        }
    }

    particles.resize(positions.size());
    particles.positions = positions;

    for (size_t i = 0; i < particles.size(); ++i) {
        particles.velocities[i] = Vec3f(0.0f);
        particles.densities[i] = 1000.0f;
        particles.pressures[i] = 0.0f;
    }

    std::cout << "Initialized " << particles.size() << " particles" << std::endl;
}

void printUsage(const char* program)
{
    std::cout << "CudaSPH - WCSPH Simulator with Discregrid Integration" << std::endl;
    std::cout << std::endl;
    std::cout << "Usage: " << program << " [config.json]" << std::endl;
    std::cout << std::endl;
    std::cout << "If no config file is provided, a file dialog will open." << std::endl;
    std::cout << std::endl;
    std::cout << "Config file format (JSON):" << std::endl;
    std::cout << "  {" << std::endl;
    std::cout << "    \"geometry_path\": \"path/to/boundary.cdf\"," << std::endl;
    std::cout << "    \"water_block_min\": [0.0, 0.5, 0.0]," << std::endl;
    std::cout << "    \"water_block_max\": [0.5, 1.0, 0.5]," << std::endl;
    std::cout << "    \"particle_radius\": 0.025," << std::endl;
    std::cout << "    \"dt\": 0.0001," << std::endl;
    std::cout << "    \"n_steps\": 1000," << std::endl;
    std::cout << "    \"output_prefix\": \"output/particles\"" << std::endl;
    std::cout << "  }" << std::endl;
}

int main(int argc, char** argv)
{
    std::string config_path;

    // Check for help flag
    if (argc >= 2) {
        std::string arg = argv[1];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        }
        config_path = arg;
    }

    // If no config path provided, open file dialog
    if (config_path.empty()) {
        std::cout << "No config file specified. Opening file dialog..." << std::endl;
        config_path = openConfigFileDialog("Select Simulation Config (JSON)");

        if (config_path.empty()) {
            std::cerr << "No config file selected. Exiting." << std::endl;
            return 1;
        }
    }

    std::cout << "Loading config: " << config_path << std::endl;

    // Load configuration
    auto config_opt = loadSimConfig(config_path);
    if (!config_opt) {
        std::cerr << "Failed to load config file" << std::endl;
        return 1;
    }

    SimConfig config = *config_opt;

    std::cout << "=== CudaSPH WCSPH Simulator ===" << std::endl;
    std::cout << std::endl;

    // Load boundary grid if specified
    GridTransfer transfer;
    CudaGridDevice device_grid = {};
    bool has_grid = false;

    if (!config.geometry_path.empty()) {
        std::cout << "Loading boundary grid: " << config.geometry_path << std::endl;
        if (loadGridFromConfig(transfer, config)) {
            if (transfer.uploadToDevice(device_grid)) {
                has_grid = true;
                const auto& grid_params = transfer.getParams();
                std::cout << "Grid loaded with " << grid_params.n_fields << " fields" << std::endl;
                std::cout << "Domain: [" << grid_params.domain_min.x << ", " << grid_params.domain_min.y << ", " << grid_params.domain_min.z << "] - ["
                          << grid_params.domain_max.x << ", " << grid_params.domain_max.y << ", " << grid_params.domain_max.z << "]" << std::endl;
            }
        }
        if (!has_grid) {
            std::cerr << "Warning: Failed to load grid, continuing without boundary" << std::endl;
        }
    }

    // Initialize particles from config
    Particles particles;
    double spacing = config.particle_radius * 2.0;
    initializeParticles(particles, config.water_block_min, config.water_block_max, spacing);

    // Allocate and upload particles to GPU
    particles.allocateDevice();
    particles.uploadToDevice();

    // Setup WCSPH parameters
    WCSPHParams wcsph_params;
    wcsph_params.dt = static_cast<float>(config.dt);
    wcsph_params.particle_radius = static_cast<float>(config.particle_radius);
    wcsph_params.gravity = Vec3f(0.0f, static_cast<float>(config.gravity), 0.0f);

    // Simulation loop
    std::cout << std::endl;
    std::cout << "Starting simulation:" << std::endl;
    std::cout << "  Water block: [" << config.water_block_min.x << ", " << config.water_block_min.y << ", " << config.water_block_min.z << "] - ["
              << config.water_block_max.x << ", " << config.water_block_max.y << ", " << config.water_block_max.z << "]" << std::endl;
    std::cout << "  Particle radius: " << config.particle_radius << std::endl;
    std::cout << "  Steps: " << config.n_steps << std::endl;
    std::cout << "  dt: " << config.dt << std::endl;
    std::cout << "  Output: " << config.output_prefix << "_XXXXXX.vtu" << std::endl;
    std::cout << std::endl;

    // Create async VTU writer
    VTUFrameWriter writer(config.output_prefix);

    // Download initial state and write
    particles.downloadFromDevice();
    writer.writeFrame(
        particles.positions.data(),
        particles.velocities.data(),
        particles.densities.data(),
        "density",
        particles.size()
    );

    for (int step = 0; step < config.n_steps; ++step) {
        // Run WCSPH kernel on GPU
        launchWCSPHKernel(particles.d_particles, wcsph_params);

        // Output
        if ((step + 1) % config.output_interval == 0) {
            // Download from GPU only when writing output
            particles.downloadFromDevice();

            writer.writeFrame(
                particles.positions.data(),
                particles.velocities.data(),
                particles.densities.data(),
                "density",
                particles.size()
            );

            std::cout << "Step " << (step + 1) << "/" << config.n_steps
                      << " - Frame " << writer.frameNumber() << " written" << std::endl;
        }
    }

    // Wait for async writes to complete
    writer.flush();

    // Cleanup
    particles.freeDevice();

    if (has_grid) {
        transfer.freeDevice(device_grid);
    }

    std::cout << std::endl;
    std::cout << "Simulation complete. " << writer.frameNumber() << " frames written." << std::endl;

    return 0;
}
