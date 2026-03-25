#pragma once

#include <CudaSPH/common/types.h>
#include <string>
#include <optional>

namespace cudasph {

// Configuration for test_grid_sampling
struct TestConfig {
    std::string geometry_path;  // Path to .cdf or .obj file
    std::string output_path;    // Output directory for results
    int n_tests = 10000;        // Number of test samples

    // SDF generation settings (only used if geometry_path is .obj)
    int sdf_resolution[3] = {50, 50, 50};
    bool sdf_invert = false;
};

// Configuration for main simulation
struct SimConfig {
    std::string geometry_path;  // Path to .cdf or .obj file

    // Water block dimensions
    Vec3d water_block_min{0.0, 0.0, 0.0};
    Vec3d water_block_max{1.0, 1.0, 1.0};

    // Simulation parameters
    double particle_radius = 0.025;
    double dt = 0.0001;
    double rest_density = 1000.0;
    double gravity = -9.81;
    int n_steps = 1000;
    int output_interval = 10;
    std::string output_prefix = "output/particles";

    // SDF generation settings (only used if geometry_path is .obj)
    int sdf_resolution[3] = {50, 50, 50};
    bool sdf_invert = false;

    // Volume map generation (for boundary handling)
    // smoothing_length is typically 2-4x particle_radius
    double smoothing_length = 0.1;
    bool generate_volume_map = true;
};

// Load test configuration from JSON file
std::optional<TestConfig> loadTestConfig(const std::string& json_path);

// Load simulation configuration from JSON file
std::optional<SimConfig> loadSimConfig(const std::string& json_path);

// Open file dialog to select a JSON config file
// Returns empty string if cancelled
std::string openConfigFileDialog(const std::string& title = "Select Configuration File");

// Forward declaration
class GridTransfer;

// Load grid from TestConfig (handles both .cdf and .obj with proper settings)
bool loadGridFromConfig(GridTransfer& transfer, const TestConfig& config);

// Load grid from SimConfig (handles both .cdf and .obj with proper settings)
bool loadGridFromConfig(GridTransfer& transfer, const SimConfig& config);

} // namespace cudasph
