#include <CudaSPH/common/types.h>
#include <CudaSPH/config/config.h>
#include <CudaSPH/grid/grid_transfer.h>
#include <CudaSPH/grid/cuda_grid.h>
#include <CudaSPH/io/vtk_writer.h>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>

using namespace cudasph;

// Particle data
struct Particles {
    std::vector<Vec3d> positions;
    std::vector<Vec3d> velocities;
    std::vector<double> densities;
    std::vector<double> pressures;

    size_t size() const { return positions.size(); }

    void resize(size_t n) {
        positions.resize(n);
        velocities.resize(n);
        densities.resize(n);
        pressures.resize(n);
    }
};

// Initialize particles in a block
void initializeParticles(Particles& particles, const Vec3d& min_corner, const Vec3d& max_corner, double spacing)
{
    std::vector<Vec3d> positions;

    for (double x = min_corner.x; x <= max_corner.x; x += spacing) {
        for (double y = min_corner.y; y <= max_corner.y; y += spacing) {
            for (double z = min_corner.z; z <= max_corner.z; z += spacing) {
                positions.push_back(Vec3d(x, y, z));
            }
        }
    }

    particles.resize(positions.size());
    particles.positions = positions;

    for (size_t i = 0; i < particles.size(); ++i) {
        particles.velocities[i] = Vec3d(0.0);
        particles.densities[i] = 1000.0;
        particles.pressures[i] = 0.0;
    }

    std::cout << "Initialized " << particles.size() << " particles" << std::endl;
}

// Dummy WCSPH kernel - just applies gravity
// Users should implement full WCSPH here
void dummyWCSPHKernel(Particles& particles, const SimConfig& config)
{
    // This is a placeholder - real WCSPH would:
    // 1. Find neighbors
    // 2. Compute densities
    // 3. Compute pressures
    // 4. Compute pressure forces
    // 5. Compute viscosity forces
    // 6. Apply boundary conditions (using Discregrid SDF/density maps)
    // 7. Integrate

    // For now, just apply gravity and simple integration
    Vec3d gravity(0.0, config.gravity, 0.0);

    for (size_t i = 0; i < particles.size(); ++i) {
        // Simple Euler integration
        particles.velocities[i] += gravity * config.dt;
        particles.positions[i] += particles.velocities[i] * config.dt;

        // Simple floor collision (ground at y=0)
        if (particles.positions[i].y < config.particle_radius) {
            particles.positions[i].y = config.particle_radius;
            particles.velocities[i].y *= -0.5; // Bounce with damping
        }
    }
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

    // Write initial state
    writer.writeFrame(
        particles.positions.data(),
        particles.velocities.data(),
        particles.densities.data(),
        "density",
        particles.size()
    );

    for (int step = 0; step < config.n_steps; ++step) {
        // Run dummy WCSPH kernel
        dummyWCSPHKernel(particles, config);

        // Output
        if ((step + 1) % config.output_interval == 0) {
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
    if (has_grid) {
        transfer.freeDevice(device_grid);
    }

    std::cout << std::endl;
    std::cout << "Simulation complete. " << writer.frameNumber() << " frames written." << std::endl;

    return 0;
}
