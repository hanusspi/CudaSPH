#include <CudaSPH/grid/grid_transfer.h>
#include <CudaSPH/grid/cuda_grid_sampler.cuh>
#include <CudaSPH/config/config.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <random>
#include <vector>
#include <chrono>

using namespace cudasph;

bool testGridSamplingWithTransfer(GridTransfer& transfer, int n_tests = 10000)
{
    const auto& params = transfer.getParams();
    std::cout << "Grid loaded:" << std::endl;
    std::cout << "  Domain: [" << params.domain_min.x << ", " << params.domain_min.y << ", " << params.domain_min.z << "] - ["
              << params.domain_max.x << ", " << params.domain_max.y << ", " << params.domain_max.z << "]" << std::endl;
    std::cout << "  Resolution: " << params.resolution[0] << " x " << params.resolution[1] << " x " << params.resolution[2] << std::endl;
    std::cout << "  Fields: " << params.n_fields << std::endl;

    // Upload to GPU
    CudaGridDevice device_grid;
    if (!transfer.uploadToDevice(device_grid)) {
        std::cerr << "Failed to upload grid to GPU" << std::endl;
        return false;
    }

    std::cout << "Grid uploaded to GPU" << std::endl;

    // Generate random test points within the domain (use double for generation, convert to float for GPU)
    std::vector<Vec3d> h_positions_d(n_tests);  // Double precision for CPU
    std::vector<Vec3f> h_positions_f(n_tests);  // Float precision for GPU
    std::random_device rd;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist_x(params.domain_min.x + 0.01f, params.domain_max.x - 0.01f);
    std::uniform_real_distribution<float> dist_y(params.domain_min.y + 0.01f, params.domain_max.y - 0.01f);
    std::uniform_real_distribution<float> dist_z(params.domain_min.z + 0.01f, params.domain_max.z - 0.01f);

    for (int i = 0; i < n_tests; ++i) {
        float x = dist_x(gen);
        float y = dist_y(gen);
        float z = dist_z(gen);
        h_positions_f[i] = Vec3f(x, y, z);
        h_positions_d[i] = Vec3d(x, y, z);  // Same position, double precision for CPU
    }

    // Test each field
    bool all_passed = true;

    for (uint32_t field_id = 0; field_id < params.n_fields; ++field_id) {
        std::cout << std::endl << "Testing field " << field_id << "..." << std::endl;

        // Allocate GPU memory (float precision)
        Vec3f* d_positions;
        float* d_values;
        Vec3f* d_gradients;
        bool* d_valid;

        cudaMalloc(&d_positions, n_tests * sizeof(Vec3f));
        cudaMalloc(&d_values, n_tests * sizeof(float));
        cudaMalloc(&d_gradients, n_tests * sizeof(Vec3f));
        cudaMalloc(&d_valid, n_tests * sizeof(bool));

        cudaMemcpy(d_positions, h_positions_f.data(), n_tests * sizeof(Vec3f), cudaMemcpyHostToDevice);

        // CPU interpolation results (double precision via Discregrid)
        std::vector<double> cpu_values(n_tests);
        std::vector<Vec3d> cpu_gradients(n_tests);
        std::vector<bool> cpu_valid(n_tests);

        // === WARM-UP RUNS ===
        std::cout << "  Warm-up runs..." << std::flush;

        // CPU warm-up (run once to warm caches and branch predictors)
        for (int i = 0; i < std::min(1000, n_tests); ++i) {
            double dummy_val;
            Vec3d dummy_grad;
            transfer.interpolateCPU(field_id, h_positions_d[i], dummy_val, &dummy_grad);
        }

        // GPU warm-up (run kernel once to complete JIT and warm up)
        launchInterpolation(device_grid, field_id, d_positions, d_values, d_gradients, d_valid, n_tests);
        cudaDeviceSynchronize();

        std::cout << " done" << std::endl;

        // === MEASURED CPU RUN ===
        auto cpu_start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n_tests; ++i) {
            cpu_valid[i] = transfer.interpolateCPU(field_id, h_positions_d[i], cpu_values[i], &cpu_gradients[i]);
        }
        auto cpu_end = std::chrono::high_resolution_clock::now();
        double cpu_time = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

        // === MEASURED GPU RUN ===
        cudaDeviceSynchronize();
        auto gpu_start = std::chrono::high_resolution_clock::now();

        launchInterpolation(device_grid, field_id, d_positions, d_values, d_gradients, d_valid, n_tests);

        cudaDeviceSynchronize();
        auto gpu_end = std::chrono::high_resolution_clock::now();
        double gpu_time = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

        // Copy results back (float precision)
        std::vector<float> gpu_values(n_tests);
        std::vector<Vec3f> gpu_gradients(n_tests);
        std::vector<char> gpu_valid_raw(n_tests);  // Use char since vector<bool> has no .data()

        cudaMemcpy(gpu_values.data(), d_values, n_tests * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_gradients.data(), d_gradients, n_tests * sizeof(Vec3f), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_valid_raw.data(), d_valid, n_tests * sizeof(bool), cudaMemcpyDeviceToHost);

        // Convert to bool vector
        std::vector<bool> gpu_valid(n_tests);
        for (int i = 0; i < n_tests; ++i) {
            gpu_valid[i] = gpu_valid_raw[i] != 0;
        }

        cudaFree(d_positions);
        cudaFree(d_values);
        cudaFree(d_gradients);
        cudaFree(d_valid);

        // Compare results (note: CPU is double, GPU is float - expect some difference)
        double max_value_error = 0.0;
        double max_gradient_error = 0.0;
        int valid_count = 0;
        int mismatch_count = 0;

        for (int i = 0; i < n_tests; ++i) {
            if (cpu_valid[i] != gpu_valid[i]) {
                mismatch_count++;
                continue;
            }

            if (!cpu_valid[i]) continue;
            valid_count++;

            double value_error = std::abs(cpu_values[i] - static_cast<double>(gpu_values[i]));
            max_value_error = std::max(max_value_error, value_error);

            double grad_error_x = std::abs(cpu_gradients[i].x - static_cast<double>(gpu_gradients[i].x));
            double grad_error_y = std::abs(cpu_gradients[i].y - static_cast<double>(gpu_gradients[i].y));
            double grad_error_z = std::abs(cpu_gradients[i].z - static_cast<double>(gpu_gradients[i].z));
            double grad_error = std::max(grad_error_x, std::max(grad_error_y, grad_error_z));
            max_gradient_error = std::max(max_gradient_error, grad_error);
        }

        std::cout << "  Valid samples: " << valid_count << "/" << n_tests << std::endl;
        std::cout << "  Validity mismatches: " << mismatch_count << std::endl;
        std::cout << "  Max value error: " << max_value_error << std::endl;
        std::cout << "  Max gradient error: " << max_gradient_error << std::endl;
        std::cout << "  CPU time: " << cpu_time << " ms" << std::endl;
        std::cout << "  GPU time: " << gpu_time << " ms" << std::endl;
        std::cout << "  Speedup: " << (cpu_time / gpu_time) << "x" << std::endl;

        // Relaxed tolerance for float precision (1e-4 relative error is acceptable)
        bool passed = mismatch_count == 0 && max_value_error < 1e-3 && max_gradient_error < 1e-2;
        std::cout << "  " << (passed ? "PASSED" : "FAILED") << std::endl;
        all_passed = all_passed && passed;
    }

    // Cleanup
    transfer.freeDevice(device_grid);

    return all_passed;
}

void printUsage(const char* program)
{
    std::cout << "Grid Sampling Test - Compares CPU vs GPU interpolation" << std::endl;
    std::cout << std::endl;
    std::cout << "Usage: " << program << " [config.json]" << std::endl;
    std::cout << std::endl;
    std::cout << "If no config file is provided, a file dialog will open." << std::endl;
    std::cout << std::endl;
    std::cout << "Config file format (JSON):" << std::endl;
    std::cout << "  {" << std::endl;
    std::cout << "    \"geometry_path\": \"path/to/grid.cdf\"," << std::endl;
    std::cout << "    \"output_path\": \"output/test_results\"," << std::endl;
    std::cout << "    \"n_tests\": 10000" << std::endl;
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
        config_path = openConfigFileDialog("Select Test Config (JSON)");

        if (config_path.empty()) {
            std::cerr << "No config file selected. Exiting." << std::endl;
            return 1;
        }
    }

    std::cout << "Loading config: " << config_path << std::endl;

    // Load configuration
    auto config_opt = loadTestConfig(config_path);
    if (!config_opt) {
        std::cerr << "Failed to load config file" << std::endl;
        return 1;
    }

    TestConfig config = *config_opt;

    std::cout << "=== Grid Sampling Test ===" << std::endl;
    std::cout << std::endl;

    // Load grid using config (handles .obj with resolution settings)
    GridTransfer transfer;
    if (!loadGridFromConfig(transfer, config)) {
        std::cerr << "Failed to load geometry" << std::endl;
        return 1;
    }

    bool passed = testGridSamplingWithTransfer(transfer, config.n_tests);

    std::cout << std::endl;
    std::cout << "Overall: " << (passed ? "PASSED" : "FAILED") << std::endl;

    return passed ? 0 : 1;
}
