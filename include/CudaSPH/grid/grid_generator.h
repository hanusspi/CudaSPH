#pragma once

// NOTE: This file uses Eigen (via Discregrid) - only include in .cpp files that link Discregrid

#include <Discregrid/cubic_lagrange_discrete_grid.hpp>
#include <Eigen/Dense>
#include <functional>
#include <memory>
#include <string>
#include <iostream>

namespace cudasph {

// ============================================================================
// GridGenerator: Utility for creating Discregrid fields
// ============================================================================
//
// FIELD LAYOUT CONVENTION:
//   Field 0: SDF (signed distance function) - always required
//   Field 1: Density map (for WCSPH boundary handling)
//   Field 2+: Custom fields (volume, temperature, etc.)
//
// ============================================================================

class GridGenerator {
public:
    using Vec3 = Eigen::Vector3d;
    using FieldFunction = std::function<double(const Vec3&)>;
    using SamplePredicate = std::function<bool(const Vec3&)>;

    // Load existing grid (with SDF already computed)
    static std::unique_ptr<Discregrid::CubicLagrangeDiscreteGrid>
    loadGrid(const std::string& filename) {
        return std::make_unique<Discregrid::CubicLagrangeDiscreteGrid>(filename);
    }

    // ========================================================================
    // Add density map field (Field 1) - for WCSPH boundary handling
    // ========================================================================
    // This integrates the SPH kernel over the boundary to compute
    // the density contribution from the solid boundary.
    //
    // Parameters:
    //   grid: The grid with SDF in field 0
    //   smoothing_length: SPH kernel support radius (h)
    //   rest_density: Reference fluid density (rho0)
    //
    static void addDensityMap(
        Discregrid::CubicLagrangeDiscreteGrid* grid,
        double smoothing_length,
        double rest_density,
        bool verbose = true)
    {
        double h = smoothing_length;
        double h3 = h * h * h;
        double k = 8.0 / (M_PI * h3);  // Cubic kernel normalization

        // SPH cubic kernel
        auto W = [k, h](double r) -> double {
            double q = r / h;
            if (q > 1.0) return 0.0;
            if (q <= 0.5) {
                double q2 = q * q;
                double q3 = q2 * q;
                return k * (6.0 * q3 - 6.0 * q2 + 1.0);
            } else {
                double _1mq = 1.0 - q;
                return k * (2.0 * _1mq * _1mq * _1mq);
            }
        };

        // Gamma function: linear ramp from boundary
        auto gamma = [&](const Vec3& x) -> double {
            double dist = grid->interpolate(0u, x);  // Query SDF
            if (dist > h) return 0.0;
            if (dist < 0.0) return 1.0;
            return 1.0 - dist / h;
        };

        // Density function: integrate kernel over boundary region
        auto density_func = [&](const Vec3& x) -> double {
            double dist = grid->interpolate(0u, x);
            if (dist > 2.0 * h) return 0.0;

            // Simple numerical integration (could use Gauss quadrature)
            double sum = 0.0;
            int samples = 10;
            double dx = 2.0 * h / samples;

            for (int i = 0; i < samples; ++i) {
                for (int j = 0; j < samples; ++j) {
                    for (int k = 0; k < samples; ++k) {
                        Vec3 xi(-h + (i + 0.5) * dx,
                                -h + (j + 0.5) * dx,
                                -h + (k + 0.5) * dx);
                        double r = xi.norm();
                        if (r < h) {
                            sum += gamma(x + xi) * W(r) * dx * dx * dx;
                        }
                    }
                }
            }

            return rest_density * sum;
        };

        // Sample predicate: only compute near the boundary
        double cell_diag = grid->cellSize().norm();
        auto predicate = [&](const Vec3& x) -> bool {
            Vec3 clamped = x.cwiseMax(grid->domain().min())
                            .cwiseMin(grid->domain().max());
            double dist = grid->interpolate(0u, clamped);
            return -6.0 * h < dist + cell_diag && dist - cell_diag < 2.0 * h;
        };

        if (verbose) std::cout << "Generating density map..." << std::endl;
        grid->addFunction(density_func, verbose, predicate);
    }

    // ========================================================================
    // Add volume map field - stores 1/density for particle volume correction
    // ========================================================================
    // Useful for computing particle volumes near boundaries where
    // the effective volume is reduced.
    //
    static void addVolumeMap(
        Discregrid::CubicLagrangeDiscreteGrid* grid,
        double smoothing_length,
        double particle_volume,
        bool verbose = true)
    {
        double h = smoothing_length;

        auto volume_func = [&](const Vec3& x) -> double {
            double dist = grid->interpolate(0u, x);  // Query SDF

            // Outside boundary: full volume
            if (dist > h) return particle_volume;

            // Inside boundary: no volume
            if (dist < 0.0) return 0.0;

            // Near boundary: reduced volume based on distance
            double fraction = dist / h;
            return particle_volume * fraction;
        };

        double cell_diag = grid->cellSize().norm();
        auto predicate = [&](const Vec3& x) -> bool {
            double dist = grid->interpolate(0u, x);
            return -h < dist + cell_diag && dist - cell_diag < 2.0 * h;
        };

        if (verbose) std::cout << "Generating volume map..." << std::endl;
        grid->addFunction(volume_func, verbose, predicate);
    }

    // ========================================================================
    // Add custom field - use your own function
    // ========================================================================
    //
    // Example: Temperature field
    //   addCustomField(grid, "temperature", [](const Vec3& x) {
    //       return 20.0 + 10.0 * x.y();  // Temperature varies with height
    //   });
    //
    // Example: Velocity field (one component)
    //   addCustomField(grid, "velocity_x", [](const Vec3& x) {
    //       return compute_velocity(x).x();
    //   });
    //
    static void addCustomField(
        Discregrid::CubicLagrangeDiscreteGrid* grid,
        const std::string& name,
        FieldFunction func,
        SamplePredicate predicate = nullptr,
        bool verbose = true)
    {
        if (verbose) std::cout << "Generating " << name << " field..." << std::endl;
        grid->addFunction(func, verbose, predicate);
    }

    // ========================================================================
    // Save grid to file
    // ========================================================================
    static void saveGrid(
        Discregrid::CubicLagrangeDiscreteGrid* grid,
        const std::string& filename)
    {
        grid->save(filename);
    }
};

// ============================================================================
// Example usage (in a .cpp file):
// ============================================================================
//
// #include <CudaSPH/grid/grid_generator.h>
//
// void generateBoundaryGrid(const std::string& sdf_file, const std::string& output_file)
// {
//     // Load existing SDF
//     auto grid = cudasph::GridGenerator::loadGrid(sdf_file);
//
//     // Add density map (field 1)
//     double smoothing_length = 0.05;
//     double rest_density = 1000.0;
//     cudasph::GridGenerator::addDensityMap(grid.get(), smoothing_length, rest_density);
//
//     // Add volume map (field 2)
//     double particle_volume = 4.0/3.0 * M_PI * pow(0.01, 3);
//     cudasph::GridGenerator::addVolumeMap(grid.get(), smoothing_length, particle_volume);
//
//     // Add custom field (field 3) - e.g., boundary temperature
//     cudasph::GridGenerator::addCustomField(grid.get(), "temperature",
//         [](const Eigen::Vector3d& x) {
//             return 300.0;  // 300 Kelvin everywhere
//         });
//
//     // Save
//     cudasph::GridGenerator::saveGrid(grid.get(), output_file);
// }
//
// ============================================================================

} // namespace cudasph
