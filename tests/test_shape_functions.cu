#include <CudaSPH/kernels/shape_functions.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <random>
#include <vector>

using namespace cudasph;

// CPU reference implementation (same algorithm as GPU)
void computeShapeFunctionsCPU(
    const Vec3d& xi,
    ShapeFunctionValues& N,
    ShapeFunctionGradients* dN)
{
    computeShapeFunctions(xi, N, dN);
}

// CUDA kernel to compute shape functions
__global__ void testShapeFunctionsKernel(
    const Vec3d* positions,
    ShapeFunctionValues* results,
    ShapeFunctionGradients* gradients,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    computeShapeFunctions(positions[idx], results[idx], &gradients[idx]);
}

bool testPartitionOfUnity()
{
    std::cout << "Testing partition of unity..." << std::endl;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    const int n_tests = 1000;
    double max_error = 0.0;

    for (int i = 0; i < n_tests; ++i) {
        Vec3d xi(dist(gen), dist(gen), dist(gen));
        ShapeFunctionValues N;
        computeShapeFunctionsCPU(xi, N, nullptr);

        double sum = 0.0;
        for (int j = 0; j < 32; ++j) {
            sum += N.N[j];
        }

        double error = std::abs(sum - 1.0);
        max_error = std::max(max_error, error);
    }

    std::cout << "  Max partition of unity error: " << max_error << std::endl;
    bool passed = max_error < 1e-10;
    std::cout << "  " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed;
}

bool testNodeInterpolation()
{
    std::cout << "Testing interpolation at nodes..." << std::endl;

    // Test that N_i(xi_j) = delta_ij
    double max_error = 0.0;

    // Node positions in reference coordinates
    const double nodes[32][3] = {
        {-1.0, -1.0, -1.0}, { 1.0, -1.0, -1.0}, {-1.0,  1.0, -1.0}, { 1.0,  1.0, -1.0},
        {-1.0, -1.0,  1.0}, { 1.0, -1.0,  1.0}, {-1.0,  1.0,  1.0}, { 1.0,  1.0,  1.0},
        {-1.0/3.0, -1.0, -1.0}, { 1.0/3.0, -1.0, -1.0},
        {-1.0/3.0, -1.0,  1.0}, { 1.0/3.0, -1.0,  1.0},
        {-1.0/3.0,  1.0, -1.0}, { 1.0/3.0,  1.0, -1.0},
        {-1.0/3.0,  1.0,  1.0}, { 1.0/3.0,  1.0,  1.0},
        {-1.0, -1.0/3.0, -1.0}, {-1.0,  1.0/3.0, -1.0},
        { 1.0, -1.0/3.0, -1.0}, { 1.0,  1.0/3.0, -1.0},
        {-1.0, -1.0/3.0,  1.0}, {-1.0,  1.0/3.0,  1.0},
        { 1.0, -1.0/3.0,  1.0}, { 1.0,  1.0/3.0,  1.0},
        {-1.0, -1.0, -1.0/3.0}, {-1.0, -1.0,  1.0/3.0},
        {-1.0,  1.0, -1.0/3.0}, {-1.0,  1.0,  1.0/3.0},
        { 1.0, -1.0, -1.0/3.0}, { 1.0, -1.0,  1.0/3.0},
        { 1.0,  1.0, -1.0/3.0}, { 1.0,  1.0,  1.0/3.0}
    };

    for (int i = 0; i < 32; ++i) {
        Vec3d xi(nodes[i][0], nodes[i][1], nodes[i][2]);
        ShapeFunctionValues N;
        computeShapeFunctionsCPU(xi, N, nullptr);

        for (int j = 0; j < 32; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            double error = std::abs(N.N[j] - expected);
            max_error = std::max(max_error, error);
        }
    }

    std::cout << "  Max interpolation error at nodes: " << max_error << std::endl;
    bool passed = max_error < 1e-10;
    std::cout << "  " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed;
}

bool testCPUvsGPU()
{
    std::cout << "Testing CPU vs GPU shape functions..." << std::endl;

    const int n_tests = 10000;

    // Generate random test points
    std::vector<Vec3d> h_positions(n_tests);
    std::random_device rd;
    std::mt19937 gen(42); // Fixed seed for reproducibility
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (int i = 0; i < n_tests; ++i) {
        h_positions[i] = Vec3d(dist(gen), dist(gen), dist(gen));
    }

    // CPU computation
    std::vector<ShapeFunctionValues> h_cpu_results(n_tests);
    std::vector<ShapeFunctionGradients> h_cpu_gradients(n_tests);

    for (int i = 0; i < n_tests; ++i) {
        computeShapeFunctionsCPU(h_positions[i], h_cpu_results[i], &h_cpu_gradients[i]);
    }

    // GPU computation
    Vec3d* d_positions;
    ShapeFunctionValues* d_results;
    ShapeFunctionGradients* d_gradients;

    cudaMalloc(&d_positions, n_tests * sizeof(Vec3d));
    cudaMalloc(&d_results, n_tests * sizeof(ShapeFunctionValues));
    cudaMalloc(&d_gradients, n_tests * sizeof(ShapeFunctionGradients));

    cudaMemcpy(d_positions, h_positions.data(), n_tests * sizeof(Vec3d), cudaMemcpyHostToDevice);

    int block_size = 256;
    int num_blocks = (n_tests + block_size - 1) / block_size;
    testShapeFunctionsKernel<<<num_blocks, block_size>>>(d_positions, d_results, d_gradients, n_tests);

    cudaDeviceSynchronize();

    std::vector<ShapeFunctionValues> h_gpu_results(n_tests);
    std::vector<ShapeFunctionGradients> h_gpu_gradients(n_tests);

    cudaMemcpy(h_gpu_results.data(), d_results, n_tests * sizeof(ShapeFunctionValues), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_gradients.data(), d_gradients, n_tests * sizeof(ShapeFunctionGradients), cudaMemcpyDeviceToHost);

    cudaFree(d_positions);
    cudaFree(d_results);
    cudaFree(d_gradients);

    // Compare results
    double max_value_error = 0.0;
    double max_gradient_error = 0.0;

    for (int i = 0; i < n_tests; ++i) {
        for (int j = 0; j < 32; ++j) {
            double value_error = std::abs(h_cpu_results[i].N[j] - h_gpu_results[i].N[j]);
            max_value_error = std::max(max_value_error, value_error);

            for (int k = 0; k < 3; ++k) {
                double grad_error = std::abs(h_cpu_gradients[i].dN[j][k] - h_gpu_gradients[i].dN[j][k]);
                max_gradient_error = std::max(max_gradient_error, grad_error);
            }
        }
    }

    std::cout << "  Max value error: " << max_value_error << std::endl;
    std::cout << "  Max gradient error: " << max_gradient_error << std::endl;

    bool passed = max_value_error < 1e-14 && max_gradient_error < 1e-14;
    std::cout << "  " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed;
}

int main()
{
    std::cout << "=== Shape Function Tests ===" << std::endl << std::endl;

    int passed = 0;
    int total = 0;

    total++; if (testPartitionOfUnity()) passed++;
    total++; if (testNodeInterpolation()) passed++;
    total++; if (testCPUvsGPU()) passed++;

    std::cout << std::endl;
    std::cout << "Results: " << passed << "/" << total << " tests passed" << std::endl;

    return (passed == total) ? 0 : 1;
}
