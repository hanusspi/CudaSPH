#include <CudaSPH/grid/grid_transfer.h>
#include <Discregrid/cubic_lagrange_discrete_grid.hpp>
#include <Discregrid/mesh/triangle_mesh.hpp>
#include <Discregrid/geometry/TriangleMeshDistance.h>
#include <sph_kernel.hpp>
#include <gauss_quadrature.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <limits>
#include <vector>

namespace cudasph {

// Helper to get file extension (lowercase)
static std::string getFileExtension(const std::string& filename)
{
    size_t pos = filename.find_last_of('.');
    if (pos == std::string::npos) return "";
    std::string ext = filename.substr(pos);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

GridTransfer::GridTransfer()
    : m_loaded(false)
{
}

GridTransfer::~GridTransfer()
{
}

bool GridTransfer::loadFromFile(const std::string& filename)
{
    std::string ext = getFileExtension(filename);

    // Auto-detect OBJ files and generate SDF
    if (ext == ".obj") {
        std::cout << "Detected OBJ file, generating SDF..." << std::endl;
        return loadFromOBJ(filename);
    }

    // Otherwise assume CDF file
    try {
        m_grid = std::make_unique<Discregrid::CubicLagrangeDiscreteGrid>(filename);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load grid from " << filename << ": " << e.what() << std::endl;
        return false;
    }

    return prepareHostData();
}

bool GridTransfer::loadFromOBJ(const std::string& obj_path,
                                const std::array<unsigned int, 3>& resolution,
                                bool invert,
                                double smoothing_length,
                                double rest_density)
{
    std::cout << "Loading mesh from: " << obj_path << std::endl;

    try {
        // Load triangle mesh
        Discregrid::TriangleMesh mesh(obj_path);
        std::cout << "Mesh loaded: " << mesh.nVertices() << " vertices, "
                  << mesh.nFaces() << " faces" << std::endl;

        // Create distance computation structure
        Discregrid::TriangleMeshDistance md(mesh);

        // Compute bounding box with small margin
        Eigen::AlignedBox3d domain;
        domain.setEmpty();
        for (const auto& v : mesh.vertices()) {
            domain.extend(v);
        }
        double margin = 1.0e-3 * domain.diagonal().norm();
        domain.max() += margin * Eigen::Vector3d::Ones();
        domain.min() -= margin * Eigen::Vector3d::Ones();

        std::cout << "Domain: [" << domain.min().transpose() << "] - ["
                  << domain.max().transpose() << "]" << std::endl;
        std::cout << "Resolution: " << resolution[0] << " x " << resolution[1]
                  << " x " << resolution[2] << std::endl;

        // Create discrete grid
        m_grid = std::make_unique<Discregrid::CubicLagrangeDiscreteGrid>(domain, resolution);

        // Define SDF function (field 0)
        Discregrid::DiscreteGrid::ContinuousFunction sdf_func;
        if (invert) {
            sdf_func = [&md](const Eigen::Vector3d& xi) {
                return -1.0 * md.signed_distance(xi).distance;
            };
        } else {
            sdf_func = [&md](const Eigen::Vector3d& xi) {
                return md.signed_distance(xi).distance;
            };
        }

        // Generate the SDF discretization
        std::cout << "Generating SDF discretization..." << std::endl;
        m_grid->addFunction(sdf_func, true);
        std::cout << "SDF generation complete (field 0)" << std::endl;

        // Generate volume map if smoothing_length > 0 (field 1)
        if (smoothing_length > 0.0) {
            std::cout << "Generating volume map with h=" << smoothing_length
                      << ", rho0=" << rest_density << "..." << std::endl;

            // Setup SPH kernel
            CubicKernel sph_kernel;
            sph_kernel.setRadius(smoothing_length);

            double h = smoothing_length;
            double cell_diag = m_grid->cellSize().norm();

            // Gamma function (boundary indicator)
            auto gamma = [&](const Eigen::Vector3d& x) -> double {
                double dist = m_grid->interpolate(0u, x);
                if (dist == std::numeric_limits<double>::max()) return 0.0;
                if (dist > h) return 0.0;
                return 1.0 - dist / h;
            };

            // Integration domain
            Eigen::AlignedBox3d int_domain(
                Eigen::Vector3d::Constant(-h),
                Eigen::Vector3d::Constant(h)
            );

            // Density/volume function (Bender 2019 style)
            auto density_func = [&](const Eigen::Vector3d& x) -> double {
                double dist = m_grid->interpolate(0u, x);
                if (dist == std::numeric_limits<double>::max()) return 0.0;
                if (dist > 2.0 * h) return 0.0;

                auto integrand = [&](const Eigen::Vector3d& xi) -> double {
                    return gamma(x + xi) * sph_kernel.W(xi);
                };

                double res = GaussQuadrature::integrate(integrand, int_domain, 30);
                return rest_density * res;
            };

            // Domain check - only compute near the boundary
            auto domain_check = [&](const Eigen::Vector3d& x_) -> bool {
                Eigen::Vector3d x = x_.cwiseMax(m_grid->domain().min())
                                      .cwiseMin(m_grid->domain().max());
                double dist = m_grid->interpolate(0u, x);
                if (dist == std::numeric_limits<double>::max()) return false;
                return -6.0 * h < dist + cell_diag && dist - cell_diag < 2.0 * h;
            };

            // Add volume map as field 1
            m_grid->addFunction(density_func, true, domain_check);
            std::cout << "Volume map generation complete (field 1)" << std::endl;

            // Reduce fields for sparse storage
            std::cout << "Reducing fields for sparse storage..." << std::endl;
            m_grid->reduceField(0u, [&](const Eigen::Vector3d&, double v) {
                return -6.0 * h < v + cell_diag && v - cell_diag < 2.0 * h;
            });
            m_grid->reduceField(1u, [&](const Eigen::Vector3d&, double v) {
                return 0.0 <= v && v <= 3.0 * rest_density;
            });
            std::cout << "Field reduction complete" << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Failed to generate grid from " << obj_path << ": " << e.what() << std::endl;
        return false;
    }

    return prepareHostData();
}

bool GridTransfer::loadFromGrid(std::unique_ptr<Discregrid::CubicLagrangeDiscreteGrid> grid)
{
    m_grid = std::move(grid);
    return prepareHostData();
}

bool GridTransfer::prepareHostData()
{
    if (!m_grid) {
        return false;
    }

    // Extract domain info (convert double to float for GPU)
    const auto& domain = m_grid->domain();
    const auto& resolution = m_grid->resolution();
    const auto& cell_size = m_grid->cellSize();
    const auto& inv_cell_size = m_grid->invCellSize();

    m_params.domain_min = Vec3f(
        static_cast<float>(domain.min().x()),
        static_cast<float>(domain.min().y()),
        static_cast<float>(domain.min().z()));
    m_params.domain_max = Vec3f(
        static_cast<float>(domain.max().x()),
        static_cast<float>(domain.max().y()),
        static_cast<float>(domain.max().z()));
    m_params.resolution[0] = resolution[0];
    m_params.resolution[1] = resolution[1];
    m_params.resolution[2] = resolution[2];
    m_params.cell_size = Vec3f(
        static_cast<float>(cell_size.x()),
        static_cast<float>(cell_size.y()),
        static_cast<float>(cell_size.z()));
    m_params.inv_cell_size = Vec3f(
        static_cast<float>(inv_cell_size.x()),
        static_cast<float>(inv_cell_size.y()),
        static_cast<float>(inv_cell_size.z()));
    m_params.n_cells = static_cast<uint32_t>(m_grid->nCells());

    // Get internal data via public getters
    const auto& nodes = m_grid->nodes();
    const auto& cells = m_grid->cells();
    const auto& cell_map = m_grid->cellMap();

    m_params.n_fields = static_cast<uint32_t>(nodes.size());

    // Prepare storage for each field
    m_host_fields.resize(m_params.n_fields);
    m_nodes_storage.resize(m_params.n_fields);
    m_cells_storage.resize(m_params.n_fields);
    m_cell_map_storage.resize(m_params.n_fields);

    for (size_t f = 0; f < m_params.n_fields; ++f) {
        // Copy nodes
        m_nodes_storage[f] = nodes[f];

        // Flatten cells array (each cell has 32 node indices)
        const auto& field_cells = cells[f];
        m_cells_storage[f].resize(field_cells.size() * 32);
        for (size_t c = 0; c < field_cells.size(); ++c) {
            for (int i = 0; i < 32; ++i) {
                m_cells_storage[f][c * 32 + i] = field_cells[c][i];
            }
        }

        // Copy cell map
        m_cell_map_storage[f] = cell_map[f];

        // Set up host field structure
        m_host_fields[f].nodes = m_nodes_storage[f].data();
        m_host_fields[f].cells = m_cells_storage[f].data();
        m_host_fields[f].cell_map = m_cell_map_storage[f].data();
        m_host_fields[f].n_nodes = m_nodes_storage[f].size();
        m_host_fields[f].n_active_cells = field_cells.size();
        m_host_fields[f].n_total_cells = m_params.n_cells;
    }

    m_loaded = true;
    return true;
}

bool GridTransfer::uploadToDevice(CudaGridDevice& device_grid)
{
    if (!m_loaded) {
        std::cerr << "Grid not loaded" << std::endl;
        return false;
    }

    device_grid.params = m_params;
    device_grid.n_fields = m_params.n_fields;

    // Allocate host-side array of field structures
    device_grid.fields = new CudaGridFieldDevice[m_params.n_fields];

    // Upload each field
    for (uint32_t f = 0; f < m_params.n_fields; ++f) {
        CudaGridFieldDevice& df = device_grid.fields[f];
        const CudaGridFieldHost& hf = m_host_fields[f];

        df.n_nodes = static_cast<uint32_t>(hf.n_nodes);
        df.n_active_cells = static_cast<uint32_t>(hf.n_active_cells);

        // Convert nodes from double to float and upload
        std::vector<float> nodes_float(hf.n_nodes);
        for (size_t i = 0; i < hf.n_nodes; ++i) {
            nodes_float[i] = static_cast<float>(hf.nodes[i]);
        }
        cudaMalloc(&df.d_nodes, hf.n_nodes * sizeof(float));
        cudaMemcpy(df.d_nodes, nodes_float.data(), hf.n_nodes * sizeof(float), cudaMemcpyHostToDevice);

        // Allocate and copy cells (32 indices per active cell)
        cudaMalloc(&df.d_cells, hf.n_active_cells * 32 * sizeof(uint32_t));
        cudaMemcpy(df.d_cells, hf.cells, hf.n_active_cells * 32 * sizeof(uint32_t), cudaMemcpyHostToDevice);

        // Allocate and copy cell map
        cudaMalloc(&df.d_cell_map, hf.n_total_cells * sizeof(uint32_t));
        cudaMemcpy(df.d_cell_map, hf.cell_map, hf.n_total_cells * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }

    // Allocate device copy of fields array
    cudaMalloc(&device_grid.d_fields, m_params.n_fields * sizeof(CudaGridFieldDevice));
    cudaMemcpy(device_grid.d_fields, device_grid.fields,
               m_params.n_fields * sizeof(CudaGridFieldDevice), cudaMemcpyHostToDevice);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error during upload: " << cudaGetErrorString(err) << std::endl;
        freeDevice(device_grid);
        return false;
    }

    return true;
}

void GridTransfer::freeDevice(CudaGridDevice& device_grid)
{
    if (device_grid.fields) {
        for (size_t f = 0; f < device_grid.n_fields; ++f) {
            CudaGridFieldDevice& df = device_grid.fields[f];
            if (df.d_nodes) cudaFree(df.d_nodes);
            if (df.d_cells) cudaFree(df.d_cells);
            if (df.d_cell_map) cudaFree(df.d_cell_map);
        }
        delete[] device_grid.fields;
        device_grid.fields = nullptr;
    }

    if (device_grid.d_fields) {
        cudaFree(device_grid.d_fields);
        device_grid.d_fields = nullptr;
    }

    device_grid.n_fields = 0;
}

bool GridTransfer::interpolateCPU(uint32_t field_id, const Vec3d& pos, double& value, Vec3d* gradient) const
{
    if (!m_grid || field_id >= m_params.n_fields) {
        return false;
    }

    Eigen::Vector3d eigen_pos(pos.x, pos.y, pos.z);
    Eigen::Vector3d eigen_grad;
    Eigen::Vector3d* grad_ptr = gradient ? &eigen_grad : nullptr;

    try {
        value = m_grid->interpolate(field_id, eigen_pos, grad_ptr);
    } catch (...) {
        return false;
    }

    if (gradient) {
        gradient->x = eigen_grad.x();
        gradient->y = eigen_grad.y();
        gradient->z = eigen_grad.z();
    }

    return true;
}

} // namespace cudasph
